# tools/aihub_calib_frames.py
"""Take evenly spaced camera frames from a bag as INT8 calibration data for Qualcomm AI Hub.

Each frame is letterboxed to SIZE x SIZE the way Ultralytics does it (aspect kept, grey 114
padding), converted to RGB, scaled to 0..1 and stored channels-first as float32, so it matches
the exported detector's input. The frames come from our own simulated downward camera, so the
INT8 model is calibrated on the images it would see in flight. The output is only used to set
INT8 ranges for a timing profile; it is not an accuracy test.

Runs inside the container (needs rosbag2_py, numpy, cv2):
  python3 tools/aihub_calib_frames.py BAG OUT.npz [--count 12] [--size 416] [--topic /camera/image_raw]
"""

import argparse

import numpy as np


def to_rgb(msg):
    """sensor_msgs/Image -> HxWx3 uint8 RGB."""
    enc = msg.encoding.lower()
    channels = {'rgb8': 3, 'bgr8': 3, 'rgba8': 4, 'bgra8': 4, 'mono8': 1}.get(enc)
    if channels is None:
        raise SystemExit(f'unsupported image encoding {msg.encoding!r}')
    raw = np.frombuffer(bytes(msg.data), np.uint8).reshape(msg.height, msg.step)
    img = raw[:, :msg.width * channels].reshape(msg.height, msg.width, channels)
    if enc == 'mono8':
        return np.repeat(img, 3, axis=2)
    if enc in ('bgr8', 'bgra8'):
        img = img[:, :, 2::-1]
    return np.ascontiguousarray(img[:, :, :3])


def letterbox(img, size):
    import cv2
    h, w = img.shape[:2]
    s = min(size / h, size / w)
    nh, nw = int(round(h * s)), int(round(w * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out


def pick(n_total, count):
    """count indices spread evenly over n_total, skipping the first and last 5 %."""
    if n_total < count:
        raise SystemExit(f'only {n_total} frames in the bag, need {count}')
    lo, hi = int(n_total * 0.05), int(n_total * 0.95) - 1
    return sorted({int(round(lo + i * (hi - lo) / max(1, count - 1))) for i in range(count)})


def open_reader(uri, topic):
    import rosbag2_py
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=uri, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    reader.set_filter(rosbag2_py.StorageFilter(topics=[topic]))
    return reader


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('bag')
    ap.add_argument('out')
    ap.add_argument('--count', type=int, default=12)
    ap.add_argument('--size', type=int, default=416)
    ap.add_argument('--topic', default='/camera/image_raw')
    args = ap.parse_args()

    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Image

    reader = open_reader(args.bag, args.topic)
    n_total = 0
    while reader.has_next():
        reader.read_next()
        n_total += 1
    wanted = set(pick(n_total, args.count))

    reader = open_reader(args.bag, args.topic)
    frames, stamps, i = [], [], 0
    while reader.has_next():
        _, data, t = reader.read_next()
        if i in wanted:
            msg = deserialize_message(data, Image)
            img = letterbox(to_rgb(msg), args.size)
            frames.append(img.transpose(2, 0, 1).astype(np.float32) / 255.0)
            stamps.append(t)
        i += 1

    arr = np.stack(frames)
    np.savez_compressed(args.out, images=arr, bag_stamps_ns=np.array(stamps, dtype=np.int64))
    print(f'{args.out}: {arr.shape[0]} frames of {n_total}, shape {arr.shape}, '
          f'range {arr.min():.3f}..{arr.max():.3f}, from {args.topic} in {args.bag}')


if __name__ == '__main__':
    main()

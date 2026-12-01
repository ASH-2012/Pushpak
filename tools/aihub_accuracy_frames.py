# tools/aihub_accuracy_frames.py
"""Build the input frames for measurement 11 (INT8 against float on the QCS6490) from a flight bag.

It picks camera frames where the flight detector published a survivor ("det" frames) and frames
at least 2 s away from any published detection ("empty" frames), skipping frames within 0.5 s of
the INT8 calibration frames, so the model is not scored on the images that set its ranges.

Each frame goes through exactly the flight preprocessing in perception_node: the BGR frame is
padded to a square of side ceil(hypot(h, w)) and rotated to the flight angles with
navigation_brain.perception_core.TTARotation. The angles come from perception_node's
tta_angles_deg in pushpak_params.yaml (12 angles; perception_core's own default has 24). Each
rotated square is resized to 416 x 416 (what Ultralytics' letterbox does to a square image) and
turned to RGB. The result is one 12-image batch per frame, the input of the batch-12 models
profiled in E26.

Saved (npz): images uint8 (N, 12, 416, 416, 3) RGB; kind ('det' or 'empty'); header_stamp_ns;
frame_hw; square side s and offsets; angles_deg; rot_mats (12, 2, 3) from TTARotation; the flight's
own published detections on those frames (flight_frame, flight_xyxy, flight_conf) as a third
reference.

Runs inside the container (needs rosbag2_py, the message types, cv2, PyYAML and navigation_brain):
  python3 tools/aihub_accuracy_frames.py bags/site_flight1 bags/aihub/m11_frames.npz
  (add --calib bags/aihub/calib_frames.npz when the bag is the one the INT8 model was calibrated on)
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from aihub_calib_frames import pick, to_rgb  # noqa: E402  (same folder: one image decoder)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PARAMS = os.path.join(ROOT, 'src', 'drone_bringup', 'config', 'pushpak_params.yaml')
IMAGE_TOPIC = '/camera/image_raw'
DET_TOPIC = '/detections/survivor'
NEAR_CALIB_S = 0.5
EMPTY_GAP_S = 2.0


def flight_angles(path=PARAMS):
    """perception_node's tta_angles_deg from the params file: the rotations flown."""
    import yaml
    with open(path) as f:
        angles = yaml.safe_load(f)['perception_node']['ros__parameters']['tta_angles_deg']
    return [int(a) for a in angles]


def stamp_ns(header):
    return int(header.stamp.sec) * 1_000_000_000 + int(header.stamp.nanosec)


def spread(items, count):
    """count items spread evenly over the list (all of them if there are fewer)."""
    if len(items) <= count:
        return list(items)
    return [items[i] for i in sorted({int(round(k * (len(items) - 1) / max(1, count - 1))) for k in range(count)})]


def choose(image_stamps, image_bag_ns, det_stamps, calib_bag_ns, n_det, n_empty):
    """Indices into the image list: (det_indices, empty_indices).

    image_stamps: header stamps (ns) of every image, in bag order; image_bag_ns: their bag times;
    det_stamps: header stamps of published detections; calib_bag_ns: bag times of calibration frames.
    """
    calib = np.asarray(sorted(calib_bag_ns), dtype=np.int64)

    def near_calib(i):
        if calib.size == 0:
            return False
        return np.min(np.abs(calib - image_bag_ns[i])) < NEAR_CALIB_S * 1e9

    by_stamp = {s: i for i, s in enumerate(image_stamps)}
    det_idx = sorted({by_stamp[s] for s in det_stamps if s in by_stamp})
    det_idx = [i for i in det_idx if not near_calib(i)]
    dets = np.asarray(sorted(det_stamps), dtype=np.int64)
    empty_idx = [i for i, s in enumerate(image_stamps)
                 if (dets.size == 0 or np.min(np.abs(dets - s)) > EMPTY_GAP_S * 1e9) and not near_calib(i)]
    return spread(det_idx, n_det), spread(empty_idx, n_empty)


def flight_batch(bgr, angles, size):
    """The 12-rotation batch exactly as perception_node builds it, resized to size x size, RGB."""
    import cv2
    from navigation_brain.perception_core import TTARotation
    h, w = bgr.shape[:2]
    s, ox, oy = TTARotation.compute_square_padding(w, h)
    padded = TTARotation.create_square_padded_image(bgr, s, ox, oy)
    imgs, mats = [], []
    for a in angles:
        rot, M = TTARotation.rotate_image(padded, a, s)
        imgs.append(cv2.resize(rot, (size, size), interpolation=cv2.INTER_LINEAR)[:, :, ::-1])
        mats.append(M)
    return np.stack(imgs), np.stack(mats).astype(np.float64), (s, ox, oy)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('bag')
    ap.add_argument('out')
    ap.add_argument('--calib', help='calib_frames.npz from tools/aihub_calib_frames.py (frames to skip)')
    ap.add_argument('--det-frames', type=int, default=12)
    ap.add_argument('--empty-frames', type=int, default=4)
    ap.add_argument('--size', type=int, default=416)
    ap.add_argument('--params', default=PARAMS, help='params file holding perception_node tta_angles_deg')
    args = ap.parse_args()

    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message
    from sensor_msgs.msg import Image
    angles = flight_angles(args.params)

    def reader(topics):
        r = rosbag2_py.SequentialReader()
        r.open(rosbag2_py.StorageOptions(uri=args.bag, storage_id='sqlite3'),
               rosbag2_py.ConverterOptions('cdr', 'cdr'))
        types = {t.name: t.type for t in r.get_all_topics_and_types()}
        missing = [t for t in topics if t not in types]
        if missing:
            raise SystemExit(f'{args.bag}: topics not recorded: {missing}')
        r.set_filter(rosbag2_py.StorageFilter(topics=topics))
        return r, types

    # pass 1: image stamps and published detections
    r, types = reader([IMAGE_TOPIC, DET_TOPIC])
    det_type = get_message(types[DET_TOPIC])
    image_stamps, image_bag_ns, dets = [], [], []
    while r.has_next():
        topic, data, t = r.read_next()
        if topic == IMAGE_TOPIC:
            image_stamps.append(stamp_ns(deserialize_message(data, Image).header))
            image_bag_ns.append(t)
        else:
            m = deserialize_message(data, det_type)
            dets.append((stamp_ns(m.header), m.bbox_x, m.bbox_y, m.bbox_x + m.bbox_w, m.bbox_y + m.bbox_h,
                         m.confidence))
    calib_bag_ns = np.load(args.calib)['bag_stamps_ns'] if args.calib else []
    det_idx, empty_idx = choose(image_stamps, image_bag_ns, [d[0] for d in dets], calib_bag_ns,
                                args.det_frames, args.empty_frames)
    print(f'{args.bag}: {len(image_stamps)} images, {len(dets)} published detections on '
          f'{len({d[0] for d in dets})} frames; chosen {len(det_idx)} det + {len(empty_idx)} empty frames')
    if not det_idx:
        raise SystemExit('no usable detection frames (none recorded, or all near calibration frames)')

    # pass 2: build the batches
    wanted = {i: 'det' for i in det_idx}
    wanted.update({i: 'empty' for i in empty_idx})
    r, _ = reader([IMAGE_TOPIC])
    batches, kinds, stamps, mats, geo, hw = [], [], [], None, None, None
    i = 0
    while r.has_next():
        _, data, _ = r.read_next()
        if i in wanted:
            msg = deserialize_message(data, Image)
            bgr = np.ascontiguousarray(to_rgb(msg)[:, :, ::-1])
            if hw is not None and bgr.shape[:2] != hw:
                raise SystemExit(f'frame size changed in the bag: {hw} then {bgr.shape[:2]}')
            imgs, mats, geo = flight_batch(bgr, angles, args.size)
            hw = bgr.shape[:2]
            batches.append(imgs)
            kinds.append(wanted[i])
            stamps.append(image_stamps[i])
        i += 1

    order = {s: k for k, s in enumerate(stamps)}
    flight = [(order[d[0]],) + d[1:] for d in dets if d[0] in order]
    np.savez_compressed(
        args.out,
        images=np.stack(batches).astype(np.uint8), kind=np.array(kinds), header_stamp_ns=np.array(stamps, np.int64),
        frame_hw=np.array(hw), square=np.array(geo), angles_deg=np.array(angles, np.float64),
        rot_mats=mats,
        flight_frame=np.array([f[0] for f in flight], np.int64),
        flight_xyxy=np.array([f[1:5] for f in flight], np.float64).reshape(-1, 4),
        flight_conf=np.array([f[5] for f in flight], np.float64))
    print(f'{args.out}: {len(batches)} frames x {len(angles)} rotations, frame {hw[1]}x{hw[0]}, '
          f'square {geo[0]}, {len(flight)} flight detections on these frames')


if __name__ == '__main__':
    main()

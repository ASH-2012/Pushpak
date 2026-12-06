# tools/test_aihub_profile.py
"""Tests for the pure parts of tools/aihub_profile.py: splitting the YOLOv8 output and the rotated calibration set."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import aihub_profile as prof  # noqa: E402  (qai_hub is optional at import)


def tiny_yolo_like(with_sigmoid=True):
    """b (1, 4, 5) and s (1, 2, 5) inputs; output0 = Concat(b, Sigmoid(s)) on axis 1, like YOLOv8's head."""
    onnx = pytest.importorskip('onnx')
    from onnx import TensorProto, helper
    b = helper.make_tensor_value_info('b', TensorProto.FLOAT, [1, 4, 5])
    s = helper.make_tensor_value_info('s', TensorProto.FLOAT, [1, 2, 5])
    out = helper.make_tensor_value_info('output0', TensorProto.FLOAT, [1, 6, 5])
    second = 'sig' if with_sigmoid else 's'
    nodes = [helper.make_node('Concat', ['b', second], ['output0'], axis=1)]
    if with_sigmoid:
        nodes.insert(0, helper.make_node('Sigmoid', ['s'], ['sig']))
    graph = helper.make_graph(nodes, 'tiny', [b, s], [out])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    model.ir_version = 8  # readable by older onnxruntime builds too
    onnx.checker.check_model(model)
    return onnx, model


def test_split_makes_two_outputs_with_the_right_shapes():
    onnx, model = tiny_yolo_like()
    prof.split_concat_output(model)
    onnx.checker.check_model(model)
    outs = {o.name: [d.dim_value for d in o.type.tensor_type.shape.dim] for o in model.graph.output}
    assert outs == {'boxes': [1, 4, 5], 'scores': [1, 2, 5]}
    assert not any(n.op_type == 'Concat' for n in model.graph.node)
    idents = {n.output[0]: n.input[0] for n in model.graph.node if n.op_type == 'Identity'}
    assert idents == {'boxes': 'b', 'scores': 'sig'}


def test_split_gives_the_same_numbers_when_onnxruntime_is_there(tmp_path):
    onnx, model = tiny_yolo_like()
    ort = pytest.importorskip('onnxruntime')
    original = str(tmp_path / 'orig.onnx')
    onnx.save(model, original)
    split = str(tmp_path / 'split.onnx')
    onnx.save(prof.split_concat_output(model), split)
    x = {'b': np.arange(20, dtype=np.float32).reshape(1, 4, 5),
         's': np.linspace(-3, 3, 10, dtype=np.float32).reshape(1, 2, 5)}
    want = ort.InferenceSession(original, providers=['CPUExecutionProvider']).run(None, x)[0]
    boxes, scores = ort.InferenceSession(split, providers=['CPUExecutionProvider']).run(['boxes', 'scores'], x)
    assert np.array_equal(np.concatenate([boxes, scores], axis=1), want)


def test_split_refuses_a_concat_without_a_sigmoid_input():
    _, model = tiny_yolo_like(with_sigmoid=False)
    with pytest.raises(SystemExit):
        prof.split_concat_output(model)


def test_calibration_from_rotated_batches(tmp_path):
    p = tmp_path / 'frames.npz'
    np.savez(p, images=np.full((2, 12, 8, 8, 3), 255, np.uint8))
    b1, b12 = prof.calib_from_batches(str(p))
    assert len(b12) == 2 and b12[0].shape == (12, 3, 8, 8) and b12[0].dtype == np.float32
    assert b12[0].max() == 1.0
    assert len(b1) == 24 and b1[0].shape == (1, 3, 8, 8)
    np.savez(p, images=np.zeros((2, 8, 8, 3), np.uint8))
    with pytest.raises(SystemExit):
        prof.calib_from_batches(str(p))


def test_default_configurations_are_the_original_four():
    got = [(t, b, a) for t, b, a in prof.select_configs(None, 'tflite')]
    assert got == [('float_b1', 1, None), ('float_b12', 12, None), ('int8_b1', 1, 'INT8'), ('int8_b12', 12, 'INT8')]


def test_w8a16_needs_the_qnn_runtime():
    with pytest.raises(SystemExit):
        prof.select_configs(['w8a16_b12'], 'tflite')
    assert prof.select_configs(['w8a16_b12', 'int8_b12'], 'qnn') == [('int8_b12', 12, 'INT8'),
                                                                     ('w8a16_b12', 12, 'INT16')]


def test_unknown_configuration_or_runtime_is_refused():
    with pytest.raises(SystemExit):
        prof.select_configs(['int16_b12'], 'qnn')
    with pytest.raises(SystemExit):
        prof.select_configs(None, 'onnx')


def test_job_names_carry_the_runtime_unless_tflite():
    assert prof.job_tag('int8_b12', 'tflite') == 'int8_b12'
    assert prof.job_tag('w8a16_b12', 'qnn') == 'w8a16_b12_qnn'
    assert prof.RUNTIMES['qnn'] == '--target_runtime qnn_dlc'

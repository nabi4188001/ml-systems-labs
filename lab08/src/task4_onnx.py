import os
import numpy as np
import torch
import onnx
import onnxruntime as ort
import common as c

# ==========================================
# Task 4: Export the fp32 baseline to ONNX, check numerical agreement (atol 1e-4), time ONNX Runtime (CPU)
# ==========================================
ATOL = 1e-4

def export(model, path):
    torch.onnx.export(model, torch.randn(1, 1, 28, 28), path, input_names=['input'], output_names=['logits'],
                      dynamic_axes={'input': {0: 'batch'}, 'logits': {0: 'batch'}}, opset_version=17)
    onnx.checker.check_model(onnx.load(path))

def ort_session(path, threads=None):
    opts = ort.SessionOptions()
    if threads is not None:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])

def ort_latency(sess, batch_size, warmup, repeats):
    x = np.random.randn(batch_size, 1, 28, 28).astype(np.float32)
    return c.lab7.measure_latency(lambda: sess.run(None, {'input': x}), warmup, repeats)[0]

if __name__ == "__main__":
    data = c.lab7.load_data()
    model = c.load_baseline()
    path = os.path.join(c.CKPT_DIR, 'baseline.onnx')
    export(model, path)
    sess = ort_session(path)

    # Numerical check on the full test set (10,000 images, batches of 1000)
    x_test, y_test = data['test']
    max_diff, n_bad, correct, agree = 0.0, 0, 0, 0
    with torch.inference_mode():
        for i in range(0, len(x_test), 1000):
            xb = x_test[i:i + 1000]
            pt = model(xb).numpy()
            ox = sess.run(None, {'input': xb.numpy()})[0]
            diff = np.abs(pt - ox)
            max_diff = max(max_diff, float(diff.max()))
            n_bad += int((diff > ATOL).sum())
            correct += int((ox.argmax(1) == y_test[i:i + 1000].numpy()).sum())
            agree += int((ox.argmax(1) == pt.argmax(1)).sum())
    allclose = n_bad == 0

    pt_lat = c.latencies(model)
    ort_lat = {'b1_ms': ort_latency(sess, 1, 30, 500),
               'b1_1thread_ms': ort_latency(ort_session(path, threads=1), 1, 30, 300),
               'b256_ms': ort_latency(sess, 256, 5, 40)}
    result = {'onnx_opset': 17, 'onnx': onnx.__version__, 'onnxruntime': ort.__version__,
              'file_bytes': os.path.getsize(path), 'max_abs_diff': max_diff, 'n_outputs_above_atol': n_bad,
              'allclose_1e-4': allclose, 'onnx_test_acc': correct / len(x_test), 'argmax_agreement': agree / len(x_test),
              'pytorch_latency': pt_lat, 'ort_latency': ort_lat}
    c.save_json(result, 'task4_onnx.json')

    lines = [f"=== Task 4: ONNX export (opset 17, onnx {onnx.__version__}, onnxruntime {ort.__version__}, CPU EP) ===", "",
             f"File size: {result['file_bytes'] / 2**20:.2f} MiB, onnx.checker: passed",
             f"Max |PyTorch - ONNX Runtime| over 10,000 x 10 logits: {max_diff:.2e}",
             f"Outputs above atol {ATOL:g}: {n_bad} -> {'PASS' if allclose else 'FAIL'}",
             f"Same predicted class: {agree / len(x_test):.2%}, ONNX test acc: {correct / len(x_test):.2%}", "",
             f"{'Runtime':<14} {'b1 ms':>7} {'b1 1thr':>8} {'b256 ms':>8}"]
    for name, lat in [('PyTorch', pt_lat), ('ONNX Runtime', ort_lat)]:
        lines.append(f"{name:<14} {lat['b1_ms']:>7.3f} {lat['b1_1thread_ms']:>8.3f} {lat['b256_ms']:>8.1f}")
    c.write_txt(lines, 'task4_onnx.txt')

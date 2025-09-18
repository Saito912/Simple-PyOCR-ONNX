import time
import argparse
import numpy as np
import onnxruntime as ort


def benchmark_model(model_path: str, input_shape: tuple, iterations: int = 100, warm_up: int = 10):
    """
    对指定的 ONNX 模型进行基准测试，并报告推理速度。

    Args:
        model_path (str): ONNX 模型的路径。
        input_shape (tuple): 模型输入的形状 (B, C, H, W)。
        iterations (int): 用于计时的推理迭代次数。
        warm_up (int): 在计时前进行的预热运行次数。
    """
    # ---- 1. 检查模型文件是否存在 ----
    try:
        assert model_path.endswith(".onnx"), "Model path must be an .onnx file."
        with open(model_path, 'rb'):
            pass
    except (AssertionError, FileNotFoundError):
        print(f"[Error] Model file not found or is not an .onnx file at: {model_path}")
        return

    print("-" * 50)
    print(f"🚀 Starting benchmark for: {model_path}")
    print(f"   Input Shape: {input_shape}")
    print(f"   Iterations: {iterations} (after {warm_up} warm-up runs)")
    print("-" * 50)

    # ---- 2. 加载 ONNX 模型并创建会话 ----
    try:
        # 使用 CPU 进行推理，可以根据需要更改为 'CUDAExecutionProvider'
        providers = ['CPUExecutionProvider']
        session = ort.InferenceSession(model_path, providers=providers)

        # 获取输入的名称
        input_name = session.get_inputs()[0].name

    except Exception as e:
        print(f"[Error] Failed to load ONNX model or create session: {e}")
        return

    # ---- 3. 创建伪输入数据 ----
    # 使用 float32 类型，这是图像模型的常见输入类型
    dummy_input = np.random.rand(*input_shape).astype(np.float32)

    # ---- 4. 模型预热 ----
    print("🔥 Warming up the model...")
    for _ in range(warm_up):
        try:
            session.run(None, {input_name: dummy_input})
        except Exception as e:
            print(f"[Error] Inference failed during warm-up: {e}")
            return
    print("✅ Warm-up complete.")

    # ---- 5. 开始计时测试 ----
    timings = []
    print(f"\n⏱️  Running {iterations} timed iterations...")
    for i in range(iterations):
        start_time = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        end_time = time.perf_counter()

        # 将时间转换为毫秒 (ms)
        duration_ms = (end_time - start_time) * 1000
        timings.append(duration_ms)
        # 简单的进度反馈
        if (i + 1) % 10 == 0:
            print(f"   ... completed {i + 1}/{iterations} runs")

    # ---- 6. 计算并打印统计结果 ----
    timings = np.array(timings)
    print("\n--- 📊 Benchmark Results ---")
    print(f"Average latency: {timings.mean():.3f} ms")
    print(f"Median latency:  {np.median(timings):.3f} ms")
    print(f"Std Deviation:   {timings.std():.3f} ms")
    print(f"Min latency:     {timings.min():.3f} ms")
    print(f"Max latency:     {timings.max():.3f} ms")
    print(f"Throughput (FPS):{1000 / timings.mean():.2f} frames/sec")
    print("-" * 50 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Benchmark ONNX model inference speed.")

    parser.add_argument('--model_path', type=str, default='models/ppocrv5_mobile_det.onnx',
                        help='Path to the .onnx model file.')

    parser.add_argument('--shape', type=int, nargs='+', default=[256, 3, 352, 96],
                        help='Input shape in BCHW format (e.g., 1 3 352 96).')

    parser.add_argument('--iterations', type=int, default=100,
                        help='Number of iterations to run for timing.')

    parser.add_argument('--warmup', type=int, default=10,
                        help='Number of warm-up iterations before timing.')

    args = parser.parse_args()

    # 校验形状参数
    if len(args.shape) != 4:
        raise ValueError("Input shape must have 4 dimensions (B, C, H, W).")

    input_shape = tuple(args.shape)

    benchmark_model(args.model_path, input_shape, args.iterations, args.warmup)

    # 你也可以在这里直接调用函数来测试固定的模型
    # print("\n\n--- Running predefined tests ---")
    # # Test Recognition Model
    # benchmark_model(
    #     model_path='models/ppocrv4_mobile_rec.onnx',
    #     input_shape=(1, 3, 48, 128),
    #     iterations=100
    # )
    # # Test Detection Model (Note: a typical shape for detection is larger, e.g., 1, 3, 736, 1280)
    # benchmark_model(
    #     model_path='models/ppocrv5_mobile_det_infer.onnx',
    #     input_shape=(1, 3, 736, 736), # Example detection shape, adjust if needed
    #     iterations=50
    # )
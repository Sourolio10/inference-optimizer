import copy
import torch
import torchvision.models as models
from torchvision.models import ResNet50_Weights
from torchvision.models.quantization import resnet50 as q_resnet50


def load_fp32():
    model = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model.eval()
    return model


def apply_dynamic(model):
    return torch.quantization.quantize_dynamic(
        copy.deepcopy(model),
        {torch.nn.Linear},
        dtype=torch.qint8,
    )


def apply_static_ptq(calibration_inputs):
    model = q_resnet50(weights=ResNet50_Weights.IMAGENET1K_V1, quantize=False)
    model.eval()

    # Try backends in order — x86 not available on all Windows builds
    for backend in ("fbgemm", "qnnpack", "onednn"):
        try:
            torch.backends.quantized.engine = backend
            print(f"  Using quantization backend: {backend}")
            break
        except RuntimeError:
            continue

    model.qconfig = torch.quantization.get_default_qconfig(
        torch.backends.quantized.engine
    )
    torch.quantization.prepare(model, inplace=True)

    with torch.no_grad():
        for x in calibration_inputs:
            model(x)

    torch.quantization.convert(model, inplace=True)
    return model


def export_onnx(model, input_tensor, path):
    model.eval()
    with torch.no_grad():
        try:
            # Force legacy exporter — compatible with ORT quantization tools
            torch.onnx.export(
                model, input_tensor, path,
                dynamo=False,
                opset_version=17,
                export_params=True,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            )
        except TypeError:
            # dynamo param not in this PyTorch build, fall back to standard call
            torch.onnx.export(
                model, input_tensor, path,
                opset_version=17,
                export_params=True,
                do_constant_folding=True,
                input_names=["input"],
                output_names=["output"],
                dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            )


def quantize_onnx(fp32_path, int8_path):
    from onnxruntime.quantization import quantize_dynamic, QuantType
    try:
        from onnxruntime.quantization import quant_pre_process
        prep_path = fp32_path.replace(".onnx", "_prep.onnx")
        quant_pre_process(fp32_path, prep_path, skip_symbolic_shape_inference=True)
        quantize_dynamic(prep_path, int8_path, weight_type=QuantType.QInt8, reduce_range=True)
        return True
    except Exception as e:
        print(f"  ONNX INT8 skipped: {e}")
        return False
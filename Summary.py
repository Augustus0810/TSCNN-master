#--------------------------------------------#
#   该部分代码只用于看网络结构，并非测试代码
#--------------------------------------------#
from contextlib import redirect_stdout
from io import StringIO

import torch
from thop import clever_format, profile
from torchsummary import summary
from model import MyNetwork

if __name__ == "__main__":
    input_shape = [224, 224]
    num_classes = 5

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model   = MyNetwork(num_classes=num_classes).to(device)
    model   = MyNetwork(num_classes=num_classes).to(device)
    # model   = CNNCAT(num_classes=num_classes).to(device)

    # torchsummary 会重复统计共享层，还会把两路输入的尺寸相乘。仅保留逐层信息。
    layers = StringIO()
    with redirect_stdout(layers):
        summary(model, [(1, *input_shape), (1, *input_shape)], device=device.type)
    print(layers.getvalue().partition("Total params:")[0], end="")
    params = sum(p.numel() for p in model.parameters())

    dummy_input1    = torch.randn(1, 1, input_shape[0], input_shape[1]).to(device)
    dummy_input2    = torch.randn(1, 1, input_shape[0], input_shape[1]).to(device)

    flops, _        = profile(model.to(device), (dummy_input1, dummy_input2), verbose=False)
    #--------------------------------------------------------#
    #   flops * 2是因为profile没有将卷积作为两个operations
    #   有些论文将卷积算乘法、加法两个operations。此时乘2
    #   有些论文只考虑乘法的运算次数，忽略加法。此时不乘2
    #   本代码选择乘2，参考YOLOX。
    #--------------------------------------------------------#
    flops           = flops * 2
    flops, formatted_params = clever_format([flops, params], "%.3f")
    print(f"FLOPs per sample: {flops}")
    print(f"Total params: {params:,} ({formatted_params})")






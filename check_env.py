"""在内存中用两组模拟图像检查 GPU，不读取实验数据或保存权重。"""
import sys

import torch
import torchvision

from model import MyNetwork


def main():
    print(f"Python {sys.version.split()[0]}  {sys.executable}")
    print(f"PyTorch {torch.__version__}  torchvision {torchvision.__version__}")
    if not torch.cuda.is_available():
        raise SystemExit("没有检测到可用的 CUDA。请检查 VS Code 选择的解释器是否为 af-fttsnet。")
    print(f"GPU: {torch.cuda.get_device_name(0)}  CUDA: {torch.version.cuda}")

    torch.manual_seed(3407)
    device = torch.device("cuda")
    model = MyNetwork(num_classes=5).to(device)
    images = torch.rand(2, 1, 224, 224, device=device)
    diffs = torch.rand_like(images)
    labels = torch.tensor([0, 1], device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    before = model.p5[-1].weight.detach().clone()
    scores = model(images, diffs)
    if scores.shape != (2, 5) or not torch.isfinite(scores).all():
        raise RuntimeError("网络输出尺寸或数值异常")
    loss = torch.nn.functional.cross_entropy(scores, labels)
    loss.backward()
    optimizer.step()
    after = model.p5[-1].weight.detach()
    if not torch.isfinite(after).all() or torch.equal(before, after):
        raise RuntimeError("分类层参数未正确更新")
    print(f"输出尺寸 {list(scores.shape)}，模型参数量 {sum(p.numel() for p in model.parameters()):,}")
    print("GPU 自检通过。已用随机输入完成前向传播、反向传播和一次参数更新。")
    print("未使用真实熔池图像，未保存模型。")


if __name__ == "__main__":
    main()

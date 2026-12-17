import gc
import time
import torch

from monai.networks.nets import UNet
from monai.losses import DiceFocalLoss

assert torch.cuda.is_available(), "CUDA is not available"

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))
print("Total VRAM:", round(
    torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
), "GB")


def test_patch(size):

    model = UNet(
        spatial_dims=3,
        in_channels=1,
        out_channels=2,
        channels=(16, 32, 64, 128),
        strides=(2, 2, 2),
        num_res_units=2,
    ).to(device)

    model.train()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-4
    )

    loss_function = DiceFocalLoss(
        to_onehot_y=True,
        softmax=True,
        gamma=2.0,
    )

    scaler = torch.amp.GradScaler("cuda")

    image = torch.randn(
        1, 1, size, size, size,
        device=device
    )

    label = torch.zeros(
        1, 1, size, size, size,
        dtype=torch.long,
        device=device
    )

    center = size // 2

    label[
        :, :,
        center-5:center+5,
        center-5:center+5,
        center-5:center+5
    ] = 1

    torch.cuda.synchronize()
    start = time.perf_counter()

    for step in range(3):

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(
            device_type="cuda",
            dtype=torch.float16
        ):
            prediction = model(image)
            loss = loss_function(prediction, label)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

    torch.cuda.synchronize()

    elapsed = (time.perf_counter() - start) / 3

    allocated = (
        torch.cuda.max_memory_allocated() / 1024**3
    )

    reserved = (
        torch.cuda.max_memory_reserved() / 1024**3
    )

    print("Status: SUCCESS")
    print(f"Loss: {loss.item():.4f}")
    print(f"Peak allocated VRAM: {allocated:.3f} GB")
    print(f"Peak reserved VRAM: {reserved:.3f} GB")
    print(f"Average step time: {elapsed:.3f} seconds")


for size in [48, 64, 96]:

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    print("\n" + "=" * 50)
    print(f"Testing patch: {size} x {size} x {size}")

    try:
        test_patch(size)

    except torch.cuda.OutOfMemoryError:
        print("Status: CUDA OUT OF MEMORY")

    gc.collect()
    torch.cuda.empty_cache()

print("\nGPU memory testing completed.")
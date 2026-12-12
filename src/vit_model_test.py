import torch
import timm

MODEL_NAME = "vit_tiny_patch16_224"

print("Loading pretrained Vision Transformer...")

model = timm.create_model(
    MODEL_NAME,
    pretrained=True,
    num_classes=4
)

model.eval()

dummy_input = torch.randn(1, 3, 224, 224)

with torch.no_grad():
    output = model(dummy_input)

print("\nMODEL TEST RESULTS")
print("Model:", MODEL_NAME)
print("Device: CPU")
print("Output shape:", tuple(output.shape))
print("Vision Transformer test completed successfully!")
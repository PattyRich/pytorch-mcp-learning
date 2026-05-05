# server.py
import os
import torch
import torchvision.transforms as transforms
from PIL import Image
from dotenv import load_dotenv
import mcp.server.stdio
import mcp.types as types
from mcp.server import Server
from mcp.server.stdio import stdio_server

load_dotenv()

# --- Load model once at startup ---
CLASSES = ['plane','car','bird','cat','deer','dog','frog','horse','ship','truck']
MODEL_PATH = os.getenv("MODEL_PATH")

class SimpleCNN(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = torch.nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = torch.nn.Conv2d(32, 64, 3, padding=1)
        self.pool = torch.nn.MaxPool2d(2, 2)
        self.fc1 = torch.nn.Linear(64 * 8 * 8, 512)
        self.fc2 = torch.nn.Linear(512, 10)
        self.relu = torch.nn.ReLU()

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 64 * 8 * 8)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

model = SimpleCNN()
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# --- MCP Server ---
server = Server("cifar-classifier")

@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="classify_image",
            description="Classifies an image using a CIFAR-10 trained model. Returns the top 3 predicted classes, confidence scores, and raw logits/probabilities for all 10 classes.",
            inputSchema={
                "type": "object",
                "properties": {
                    "image_path": {
                        "type": "string",
                        "description": "Absolute path to the image file"
                    }
                },
                "required": ["image_path"]
            }
        )
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:
    if name == "classify_image":
        image_path = arguments["image_path"]
        img = Image.open(image_path).convert("RGB")
        tensor = transform(img).unsqueeze(0)  # add batch dimension

        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.softmax(outputs, dim=1)
            top3_probs, top3_indices = torch.topk(probs, 3, dim=1)

        # Top 3
        results = []
        for i in range(3):
            label = CLASSES[top3_indices[0][i].item()]
            pct = top3_probs[0][i].item() * 100
            results.append(f"{i+1}. {label} ({pct:.1f}%)")

        # Raw output for all 10 classes
        raw_logits = outputs[0].tolist()
        raw_probs = probs[0].tolist()
        raw_lines = []
        for i, cls in enumerate(CLASSES):
            raw_lines.append(f"  {cls:<8} logit: {raw_logits[i]:7.3f}  prob: {raw_probs[i]*100:6.2f}%")

        output = (
            "Top 3 predictions:\n" + "\n".join(results) +
            "\n\nRaw output (all classes):\n" + "\n".join(raw_lines)
        )
        return [types.TextContent(type="text", text=output)]

if __name__ == "__main__":
    import asyncio

    async def main():
        async with stdio_server() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())

    asyncio.run(main())

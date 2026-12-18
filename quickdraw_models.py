"""Shared inference for the two live demos, matching quickdraw_project.ipynb."""
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

# Resolve paths from this file so either demo can launch from any working directory
MODEL_DIR = Path(__file__).resolve().parent / "models"
MODELS = {
    "Curious Noodle Network  ·  CNN": "cnn",
    "Long Story Short  ·  LSTM": "lstm",
    "Attention Seeker  ·  Transformer": "transformer",
    "The Doodler  ·  DoodleNet": "doodlenet",
}
IMAGE_SIZE = 28
CLASSES = ["cat", "dog", "bicycle", "airplane", "umbrella", "chair", "tree", "fish", "clock", "house"]

def simplify(points, tolerance):
    """Keep points that describe the shape, even when mouse events are dense."""
    if len(points) < 3:
        return points
    
    kept = {0, len(points) - 1}
    segments = [(0, len(points) - 1)]

    while segments:
        start, end = segments.pop()

        if end - start < 2:
            continue

        line = points[end] - points[start]
        offsets = points[start + 1:end] - points[start]
        length_squared = line @ line

        if length_squared:
            along = np.clip((offsets @ line) / length_squared, 0, 1)
            offsets = offsets - along[:, None] * line

        distance_squared = (offsets ** 2).sum(axis=1)
        index = int(distance_squared.argmax())

        if distance_squared[index] > tolerance ** 2:
            middle = start + 1 + index
            kept.add(middle)
            segments.extend([(start, middle), (middle, end)])
    return points[sorted(kept)]

def model_strokes(snapshot):
    """Use a visible bounding box and simplify in the 256-pixel Quick Draw space."""
    strokes = [np.asarray(stroke, dtype=float) for stroke in snapshot if stroke]
    points = np.concatenate(strokes)
    low = points.min(axis=0)
    scale = max(float(np.ptp(points, axis=0).max()), 1.0)
    return [simplify((stroke - low) * (255 / scale), 2.0).T.tolist() for stroke in strokes]

def render_sketch(strokes, fraction=1.0, *, include_order=False, include_starts=False):
    """Render a visible prefix as float32 channels with shape [C, H, W]."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")

    # count points across strokes so the cutoff can fall in the middle of a stroke
    remaining = math.ceil(sum(len(s[0]) for s in strokes) * fraction)
    visible = []

    for xs, ys in strokes:
        count = min(len(xs), remaining)

        if count:
            visible.append(np.column_stack([xs[:count], ys[:count]]).astype(float))
        remaining -= count

        if remaining <= 0:
            break

    canvas_size = (IMAGE_SIZE, IMAGE_SIZE)

    if not visible:
        return np.zeros((1 + int(include_order) + int(include_starts), *canvas_size), dtype=np.float32)

    # center and scale only what the model can see at this cutoff
    points = np.concatenate(visible)
    low, high = points.min(axis=0), points.max(axis=0)
    center = (low + high) / 2
    scale = (IMAGE_SIZE - 6) / max(float((high - low).max()), 1.0)
    # draw on a larger canvas first to smooth the edges when resizing to 28 x 28
    supersample = 4
    canvas = Image.new("L", (IMAGE_SIZE * supersample,) * 2, 0)
    pen = ImageDraw.Draw(canvas)
    width = 2 * supersample
    radius = width / 2

    if include_order:
        order_canvas = Image.new("L", canvas.size, 0)
        order_pen = ImageDraw.Draw(order_canvas)
        steps = max(len(points) - 1, 1)
        point_index = 0

    if include_starts:
        start_canvas = Image.new("L", canvas.size, 0)
        start_pen = ImageDraw.Draw(start_canvas)

    for stroke in visible:
        coords = ((stroke - center) * scale + (IMAGE_SIZE - 1) / 2) * supersample
        xy = [tuple(p) for p in coords]

        if include_starts:
            x, y = xy[0]
            start_pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)

        if len(xy) > 1:
            pen.line(xy, fill=255, width=width)

        for x, y in (xy[0], xy[-1]):
            pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)

        if include_order:
            for index, (x, y) in enumerate(xy):
                # later points are brighter. Start at 25% brightness to keep the first point visible
                tone = round(255 * (0.25 + 0.75 * point_index / steps))

                if index > 0:
                    start_x, start_y = xy[index - 1]
                    order_pen.line([xy[index - 1], xy[index]], fill=round((previous_tone + tone) / 2), width=width)
                    order_pen.ellipse((start_x - radius, start_y - radius, start_x + radius, start_y + radius), fill=previous_tone)

                order_pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill=tone)
                previous_tone = tone
                point_index += 1

    image = canvas.resize(canvas_size, Image.Resampling.LANCZOS)
    ink = np.asarray(image, dtype=np.float32) / 255.0
    channels = [ink]

    if include_order:
        order_image = order_canvas.resize(canvas_size, Image.Resampling.LANCZOS)
        order = np.asarray(order_image, dtype=np.float32) / 255.0
        channels.append(np.minimum(order, ink))

    if include_starts:
        starts = start_canvas.resize(canvas_size, Image.Resampling.LANCZOS)
        channels.append(np.asarray(starts, dtype=np.float32) / 255.0)

    return np.stack(channels)


def sketch_to_sequence(strokes, fraction=1.0):
    """Return [x, y, dx, dy, new_stroke] at each visible point."""
    if not 0 < fraction <= 1:
        raise ValueError("Completion must be in (0, 1].")

    remaining = math.ceil(sum(len(xs) for xs, _ in strokes) * fraction)
    chunks = []

    for xs, ys in strokes:
        count = min(len(xs), remaining)
        if count:
            points = np.zeros((count, 5), dtype=np.float32)
            points[:, 0] = xs[:count]
            points[:, 1] = ys[:count]
            points[0, 4] = 1
            chunks.append(points)
        remaining -= count

        if remaining == 0:
            break

    if not chunks:
        raise ValueError("The sketch needs at least one point.")

    sequence = np.concatenate(chunks)
    xy = sequence[:, :2]
    # the bounding box of full drawing would reveal information about future strokes
    low, high = xy.min(axis=0), xy.max(axis=0)
    xy[:] = (xy - (low + high) / 2) / max(float((high - low).max()), 1.0)
    sequence[1:, 2:4] = np.diff(xy, axis=0)
    # A pen lift adds no movement to the next stroke
    sequence[sequence[:, 4] == 1, 2:4] = 0

    return torch.from_numpy(sequence)

def add_geometry(sequence):
    points = sequence.numpy()
    xy = points[:, :2]
    movement = points[:, 2:4]

    # Movement between consecutive points
    step = np.linalg.norm(movement, axis=1)
    # A stationary point should have zero direction without dividing by zero
    safe_step = np.where(step > 0, step, 1)
    direction = movement / safe_step[:, None]

    # turn between consecutive directions. Stroke starts have zero movement
    x, y = direction.T
    turns = np.zeros_like(direction)
    turns[1:, 0] = x[:-1] * y[1:] - y[:-1] * x[1:]  # sine
    turns[1:, 1] = x[:-1] * x[1:] + y[:-1] * y[1:]  # cosine

    # assign each point its stroke starting index
    starts = np.flatnonzero(points[:, 4])
    points_per_stroke = np.diff(np.r_[starts, len(points)])
    start_for_point = np.repeat(starts, points_per_stroke)

    total_distance = np.cumsum(step, dtype=np.float64)
    path = total_distance - total_distance[start_for_point]
    direct_distance = np.linalg.norm(xy - xy[start_for_point], axis=1)
    # a straight stroke has the same direct distance and path length, giving a ratio of 1
    straightness = np.divide(direct_distance, path, out=np.zeros_like(path), where=path > 0)
    features = np.column_stack((points, step, direction, turns, path, straightness))

    return torch.from_numpy(features.astype(np.float32))

class CNN(nn.Module):
    def __init__(self, n_classes, input_channels=1, convs_per_block=1, classifier_hidden_size=64):
        super().__init__()
        layers = []
        channels = input_channels

        for width in (32, 64, 128):
            for _ in range(convs_per_block):
                layers.extend([
                    nn.Conv2d(channels, width, kernel_size=3, padding=1),
                    nn.BatchNorm2d(width),
                    nn.ReLU(),
                ])
                channels = width

            if width != 128:
                layers.append(nn.MaxPool2d(2))

        # Reduce each 7 x 7 feature map to 2 x 2 to keep some spatial information
        layers.append(nn.AvgPool2d(kernel_size=4, stride=3))
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 2 * 2, classifier_hidden_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(classifier_hidden_size, n_classes),
        )

    def forward(self, images):
        return self.classifier(self.features(images))


class LSTM(nn.Module):
    def __init__(self, n_classes, hidden_size=64, input_size=12):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.backward_lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.classifier = nn.Linear(2 * hidden_size, n_classes)

    def forward(self, sequences, lengths):
        lengths = lengths.to(sequences.device)
        batch_indices = torch.arange(sequences.size(0), device=sequences.device)
        steps = torch.arange(sequences.size(1), device=sequences.device)[None, :]
        # Reverse only the visible points so padding cannot enter the backward summary
        reverse_indices = torch.where(steps < lengths[:, None], lengths[:, None] - 1 - steps, steps)
        reverse_inputs = sequences.gather(1, reverse_indices[:, :, None].expand_as(sequences))
        forward, _ = self.lstm(sequences)
        backward, _ = self.backward_lstm(reverse_inputs)
        # Take the last real point in each direction since shorter sequences end in padding
        last = (batch_indices, lengths - 1)
        return self.classifier(torch.cat((forward[last], backward[last]), dim=1))

class Transformer(nn.Module):
    def __init__(self, n_classes, width, heads, layers, feedforward, dropout, input_size=5):
        super().__init__()
        self.project = nn.Linear(input_size, width)
        frequencies = torch.exp(-math.log(10000) * torch.arange(0, width, 2) / width)
        self.register_buffer("frequencies", frequencies)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=heads, dim_feedforward=feedforward,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.classifier = nn.Linear(width, n_classes)

    def forward(self, points, lengths):
        steps = torch.arange(points.size(1), device=points.device)
        padding = steps[None, :] >= lengths[:, None]
        # Encode the position of each point so attention can distinguish drawing order
        angles = steps[:, None] * self.frequencies
        position = torch.cat((angles.sin(), angles.cos()), dim=-1)
        x = self.project(points) * math.sqrt(self.project.out_features) + position
        states = self.encoder(x, src_key_padding_mask=padding)
        # Pool only real points because the attention mask excludes padded keys only
        states = states.masked_fill(padding.unsqueeze(-1), 0)
        pooled = states.sum(dim=1) / lengths[:, None]

        return self.classifier(pooled)

class DoodleNet(nn.Module):
    def __init__(self, n_classes):
        super().__init__()
        layers = []
        channels = 1

        for width in (16, 32, 64):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1), nn.ReLU(), nn.Conv2d(width, width, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)])
            channels = width

        self.features = nn.Sequential(*layers)
        self.hidden = nn.Linear(576, 512)
        self.output = nn.Linear(512, n_classes)

    def forward(self, images):
        """Return class logits for [batch, 1, 28, 28] float images."""
        # Match the original channels last order before flattening for the pretrained dense layer
        features = self.features(images).permute(0, 2, 3, 1).flatten(1)
        return self.output(self.hidden(features).tanh())

def load_model(family):
    # The notebook saves state dicts, so the layers must match its training cells
    n = len(CLASSES)
    if family == "cnn":
        model = CNN(n, input_channels=3, convs_per_block=4, classifier_hidden_size=128)
    elif family == "lstm":
        model = LSTM(n, input_size=12)
    elif family == "transformer":
        model = Transformer(n, width=64, heads=4, layers=4, feedforward=128, dropout=.1, input_size=12)
    elif family == "doodlenet":
        # The fine-tuned classifier already outputs the ten project classes in order
        model = DoodleNet(n)
    else:
        raise ValueError(f"Unknown model {family}")

    path = MODEL_DIR / family / "model.pt"
    weights = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    return model.eval()

@torch.inference_mode()
def probabilities(model, family, strokes):
    if family in ("cnn", "doodlenet"):
        # Only the CNN was trained with drawing order and stroke starts
        extra = family == "cnn"
        image = render_sketch(strokes, include_order=extra, include_starts=extra)
        logits = model(torch.from_numpy(image).unsqueeze(0))
    else:
        points = add_geometry(sketch_to_sequence(strokes))
        logits = model(points.unsqueeze(0), torch.tensor([len(points)]))

    return logits.softmax(dim=1)[0].numpy()

class LiveModels:
    """Load each notebook checkpoint once on the drawing window's CPU worker."""
    def __init__(self):
        self.cache = {}

    def guess(self, model_name, snapshot):
        family = MODELS[model_name]
        if family not in self.cache:
            self.cache[family] = load_model(family)
        if not snapshot:
            return []

        scores = probabilities(self.cache[family], family, model_strokes(snapshot))
        return [(CLASSES[i].capitalize(), float(scores[i])) for i in np.argsort(-scores)[:3]]
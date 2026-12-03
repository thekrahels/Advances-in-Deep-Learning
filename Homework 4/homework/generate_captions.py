from pathlib import Path

import fire
from matplotlib import pyplot as plt

from .generate_qa import draw_detections, extract_frame_info, extract_kart_objects, extract_track_info

import json

def generate_caption(info_path: str, view_index: int, img_width: int = 150, img_height: int = 100) -> list:
    """
    Generate caption for a specific view.
    """
    # 1. Ego car
    # {kart_name} is the ego car.

    # 2. Counting
    # There are {num_karts} karts in the scenario.

    # 3. Track name
    # The track is {track_name}.

    # 4. Relative position
    # {kart_name} is {position} of the ego car.

    #raise NotImplementedError("Not implemented")
    karts = extract_kart_objects(info_path, view_index, img_width=img_width, img_height=img_height,)

    track_name = extract_track_info(info_path)

    captions = []

    ego_kart = next((kart for kart in karts if kart["is_center_kart"]),None,)

    if ego_kart is None:
        return []

    captions.append(f"{ego_kart['kart_name']} is the ego car.")

    captions.append(f"There are {len(karts)} karts in the scene.")

    captions.append(f"The track is {track_name}.")

    ego_x = ego_kart["center"][0]
    ego_y = ego_kart["center"][1]

    for kart in karts:
        if kart["is_center_kart"]:
            continue

        kart_x = kart["center"][0]
        kart_y = kart["center"][1]
        kart_name = kart["kart_name"]

        if kart_x < ego_x:
            horizontal_position = "left"
        else:
            horizontal_position = "right"

        if kart_y < ego_y:
            depth_position = "front"
        else:
            depth_position = "back"

        position = f"{depth_position} and {horizontal_position}"

        captions.append(
            f"{kart_name} is {position} of the ego car."
        )

        if depth_position == "front":
            captions.append(
                f"{kart_name} is in front of the ego car."
            )
        else:
            captions.append(
                f"{kart_name} is behind the ego car."
            )

        captions.append(
            f"{kart_name} is {horizontal_position} of the ego car."
        )

    return captions


def check_caption(info_file: str, view_index: int):
    captions = generate_caption(info_file, view_index)

    print("\nCaption:")
    print("-" * 50)
    for i, caption in enumerate(captions):
        print(f"{i + 1}. {caption}")
        print("-" * 50)

    info_path = Path(info_file)
    base_name = info_path.stem.replace("_info", "")
    image_file = list(info_path.parent.glob(f"{base_name}_{view_index:02d}_im.jpg"))[0]

    annotated_image = draw_detections(str(image_file), info_file)

    plt.figure(figsize=(12, 8))
    plt.imshow(annotated_image)
    plt.axis("off")
    plt.title(f"Frame {extract_frame_info(str(image_file))[0]}, View {view_index}")
    plt.show()


"""
Usage Example: Visualize QA pairs for a specific file and view:
   python generate_captions.py check --info_file ../data/valid/00000_info.json --view_index 0

You probably need to add additional commands to Fire below.
"""

def generate_dataset(
    data_dir: str = "data/train",
    output_file: str = "data/matts_kart_bot_captions.json",
    max_frames: int | None = None,
):
    """
    Generate caption training data for Matt's Kart Bot.
    """
    data_path = Path(data_dir)
    info_files = sorted(data_path.glob("*_info.json"))

    if max_frames is not None:
        info_files = info_files[:max_frames]

    all_captions = []

    for info_file in info_files:
        frame_id = info_file.stem.replace("_info", "")

        for view_index in range(10):
            image_name = f"{frame_id}_{view_index:02d}_im.jpg"
            image_path = data_path / image_name

            if not image_path.exists():
                continue

            captions = generate_caption(str(info_file), view_index)

            for caption in captions:
                all_captions.append(
                    {
                        "image_file": f"train/{image_name}",
                        "caption": caption,
                    }
                )

    with open(output_file, "w") as f:
        json.dump(all_captions, f, indent=2)

    print(f"Processed {len(info_files)} frames")
    print(f"Generated {len(all_captions)} captions")
    print(f"Saved to {output_file}")

def main():
    fire.Fire({"check": check_caption, "generate": generate_dataset,})


if __name__ == "__main__":
    main()

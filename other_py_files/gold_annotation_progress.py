import json

json_file = "/home/ujjwal/bnasr-moelora/results/gold_annotation_progress.json"


# Store duplicate keys
duplicate_keys = []


def detect_duplicates(pairs):
    data = {}

    for key, value in pairs:
        if key in data:
            duplicate_keys.append(key)

        data[key] = value

    return data


# Load JSON while detecting duplicate audio filenames
with open(json_file, "r", encoding="utf-8") as f:
    data = json.load(
        f,
        object_pairs_hook=detect_duplicates
    )


# Print results
if duplicate_keys:
    print(f"\n⚠️ Found {len(duplicate_keys)} duplicate audio filename(s):\n")

    for name in duplicate_keys:
        print(name)

else:
    print("\n✅ No duplicate audio filenames found!")
    print(f"Total unique audio files: {len(data)}")
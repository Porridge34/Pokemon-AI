from rembg import remove
from PIL import Image
import os
import shutil

def get_transparent_dataset(source, dest):
    if os.path.exists(dest):
        print("dest already exists.")
        return
    shutil.copytree(source, dest)
    for root, dirs, files in os.walk(dest):
        for file in files:
            if file.lower().endswith('.png'):
                file_path = os.path.join(root, file)

                try:
                    input_img = Image.open(file_path)
                    output = remove(input_img)
                    os.remove(file_path)
                    output.save(file_path, "PNG")
                except Exception as e:
                    print(f"failed to process {file}. {e}")

get_transparent_dataset('gen1_pokemon', 'gen1_pokemon_rembg')
print('done')
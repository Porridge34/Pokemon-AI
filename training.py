from fastai.vision.all import *

def train(data_path, model_name):
    print(f"starting training for: {model_name}")
    path = Path(data_path)

    pokemon_data = DataBlock(
        blocks = (ImageBlock, CategoryBlock),
        get_items = get_image_files,
        splitter=RandomSplitter(valid_pct = 0.2, seed = 42),
        get_y = parent_label,
        item_tfms = Resize(256),
        batch_tfms=aug_transforms(size=224, min_scale = 0.75)
    )

    dls = pokemon_data.dataloaders(path)

    learn = vision_learner(dls, resnet34, metrics=error_rate)
    learn.lr_find()

    learn.fine_tune(10, base_lr = 3e-3)

    export = f"{model_name}.plk"
    learn.export(export)

if __name__ == '__main__':
    train('gen1_pokemon', 'model_original')
    train('gen1_pokemon_rembg', 'model_rembg')
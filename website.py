import gradio as gr
from fastai.vision.all import *

learn = load_learner('model_original.plk')

def predict(img):
    pred_class, pred_idx, probs = learn.predict(img)
    vocab = learn.dls.vocab
    probability_dict = {vocab[i]: float(probs[i]) for i in range(len(vocab))}

    return probability_dict

app = gr.Interface(
    fn = predict,
    inputs = gr.Image(type = "pil"),
    outputs = gr.Label(num_top_classes = 5),
    title = "Who's That Pokemon?",
    description= "Upload an image of a generation 1 Pokemon and my model will make its best guess!"
)

if __name__ == '__main__':
    app.launch(share = True)
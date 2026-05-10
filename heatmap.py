from fastai.vision.all import *

def show_heatmap(model, image):
    learn = load_learner(model)
    img = PILImage.create(image)

    x, = first(learn.dls.test_dl([img]))

    last_conv_layer = learn.model[0]

    with hook_output(last_conv_layer) as hook_act:
        with hook_output(last_conv_layer, grad = True) as hook_grad:
            preds = learn.model.eval()(x)
            pred_idx = preds[0].argmax()
            preds[0, pred_idx].backward()

    acts = hook_act.stored[0].cpu()
    grads = hook_grad.stored[0][0].cpu()

    weights = grads.mean(dim=[1,2], keepdim = True)
    cam_map = (weights * acts).sum(0)

    cam_map = F.relu(cam_map)

    _, ax = plt.subplots(figsize = (6, 6))
    img.show(ctx = ax)

    ax.imshow(cam_map, alpha = 0.6, extent=(0, img.shape[1], img.shape[0], 0), interpolation='bilinear', cmap='magma')
    predicted_name = learn.dls.vocab[pred_idx]
    plt.title(f"Model focus for {predicted_name}")
    plt.show()

if __name__ == '__main__':
    filepath = input('Enter image filepath:')
    model = input('enter model name:')
    show_heatmap(model, filepath)
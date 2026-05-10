from fastai.vision.all import *
import os

def test(model, test_dir):
    learn = load_learner(model)
    test = get_image_files(test_dir)

    total_images = len(test)
    correct = 0
    top_5 = 0
    missed = []
    guesses = []

    for img in test:
        filename = img.name
        true_label = filename.split(' card')[0]
        predicted, _, probs = learn.predict(img)
        vocab = learn.dls.vocab

        if predicted.lower() == true_label.lower():
            correct += 1
        top_5_guesses = [vocab[i].lower() for i in probs.argsort(descending=True)[:5]]

        if true_label.lower() in top_5_guesses:
            top_5 += 1
        else:
            print(f"Missed {filename}. Top 5 guesses: {top_5_guesses}")
            missed.append(filename)
            guesses.append(top_5_guesses)
    
    acc = (correct/total_images) * 100
    top_5_acc = (top_5/total_images) * 100
    print(f"accuracy: {acc}")
    print(f"in the top 5: {top_5_acc}")
    return missed, guesses

if __name__ == '__main__':
    missed_original, guesses_original = test('model_original.plk', 'test set')
    missed_rembg, guesses_rembg = test('model_rembg.plk', 'test set')
    for i in range(len(missed_original)):
        if missed_original[i] in missed_rembg:
            print(f"Both models missed {missed_original[i]}. They guessed {guesses_original[i]} and {guesses_rembg[missed_rembg.index(missed_original[i])]}")
        else:
            print(f"Original model missed {missed_original[i]}. It guessed {guesses_original[i]}")
    for i in range(len(missed_rembg)):
        if missed_rembg[i] not in missed_original:
            print(f"Removed background model missed {missed_rembg[i]}. It guessed {guesses_rembg[i]}")
"""Demo app: photo in, recycling bin out.

  python predict.py feats/trashnet.npz photo1.jpg [photo2.jpg ...]

Trains the final model (ResNet50 features + RBF SVM, C=10, chosen by CV in
evaluate.py) on all of TrashNet, then classifies each photo.
"""
import sys

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import CLASSES, center_square, load_rgb


# Thresholds for decide(); see its docstring.
MIN_CONFIDENCE = 0.5   # below this, the app does not name a bin
MIN_MARGIN = 0.2       # if the top two are closer than this, show both


def decide(probs):
    """Turn the model's class probabilities into the message shown to the user.

    probs: dict {class_name: probability}, sums to 1.
    Returns the text the app displays.

    A wrong bin is worse than "not sure": one glass jar in the paper bin can
    contaminate a whole batch, so the app only names a bin when it is
    confident. Metal is often confused with glass (shiny surfaces), so when
    the top two classes are close, the app shows both and asks the user to
    check the item.
    """
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    (c1, p1), (c2, p2) = ranked[0], ranked[1]
    if p1 < MIN_CONFIDENCE:
        return "Not sure. Please check your local recycling rules."
    if p1 - p2 < MIN_MARGIN:
        return (f"Probably {c1.upper()} ({p1:.0%}) or {c2.upper()} ({p2:.0%}). "
                "Please check the item.")
    return f"Put it in the {c1.upper()} bin ({p1:.0%} confident)"


def main():
    from tensorflow.keras.applications import resnet50

    D = np.load(sys.argv[1])
    clf = make_pipeline(StandardScaler(), SVC(C=10, kernel="rbf", probability=True, random_state=0))
    clf.fit(D["resnet"], D["y"])
    net = resnet50.ResNet50(weights="imagenet", include_top=False, pooling="avg")
    for path in sys.argv[2:]:
        x = np.asarray(center_square(load_rgb(path)).resize((224, 224)), dtype=np.float32)[None]
        p = clf.predict_proba(net.predict(resnet50.preprocess_input(x), verbose=0))[0]
        probs = {CLASSES[c]: float(v) for c, v in zip(clf.classes_, p)}
        print(path, "->", decide(probs))


if __name__ == "__main__":
    main()

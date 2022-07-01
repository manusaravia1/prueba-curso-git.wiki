Welcome to the prueba-curso-git wiki!

<p>from typing import Any</p>

from typing import Any
from cog import BasePredictor, Input, Path
from tensorflow.keras.applications import InceptionV3, MobileNetV2
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image as keras_image
from tensorflow.keras.applications.inception_v3 import (
    preprocess_input,
)
import numpy as np
import os

from cog import BasePredictor, Path, Input
import torch
import json

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

label_dict_7_classes = {
    0: "car_dashboard",
    1: "car_internal",
    2: "car_outer",
    3: "chassis_engine_number",
    4: "document",
    5: "other",
    6: "speedometer_odometer",
}

label_dict_binary = {
    0: "damage",
    1: "no_damage",
}

dict_output = {}

isInception = True
isNotBinary = False


class Predictor(BasePredictor):
    def setup(self):
        """Load the model into memory to make running multiple predictions efficient"""
        if isNotBinary:
            if isInception:
                print("<<<InceptionV3>>>")
                self.net = load_model("model_inceptionv3_ckpt.h5")
            else:
                print("<<<MobileNetV2>>>")
                self.net = load_model("model_mobilenet_ckpt.h5")
        else:
            if isInception:
                print("<<<InceptionV3>>>")
                self.net = load_model("cropsmodel_inceptionV3_ckpt.h5")
            else:
                print("<<<MobileNetV2>>>")
                self.net = load_model("cropsmodel_mobilenetV2_ckpt.h5")

    def predict(
        self,
        image: Path = Input(description="Image to enlarge"),
    ) -> Path:
        """Run a single prediction on the model"""
        # ... pre-processing ...
        size = (299, 299)
        if not isInception:
            size = (224, 224)
        img = keras_image.load_img(image, target_size=size)
        x = keras_image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        input = x
        preds = self.net(input)
        print(preds)
        # ... post-processing ...
        clase_predicha = np.argmax(preds)
        nombre_clase_predicha = ""
        if isNotBinary:
            nombre_clase_predicha = label_dict_7_classes[clase_predicha]
        else:
            nombre_clase_predicha = label_dict_binary[clase_predicha]

        dict_output[nombre_clase_predicha] = str(preds[0].numpy().max())
        # dict_output[nombre_clase_predicha] = preds[0].numpy().max()
        print(dict_output)
        json_output = json.dumps(dict_output)
        return json_output


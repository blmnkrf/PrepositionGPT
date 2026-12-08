
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

import matplotlib.pyplot as plt
import pandas as pd
import os

torch.manual_seed(0)

raw_df = pd.read_csv("Data/Raw Prepositions Dataset.csv")

MODEL_INPUTS = 1 # The input is the verb
EMBEDDING_SIZE = 16
LAYER_1_PARAMETERS = 32
LAYER_2_PARAMETERS = 64

TEST_PERCENTAGE = 0.2 # Train on 80% of the data, test on 20%
RANDOM_SHUFFLE = 57 # Random number I pulled out

LEARNING_RATE = 0.01 # Lower this if you don't see improvements
GENERATIONS = 1000

# Encode verbs and prepositions as integer IDs
verb_encoder = LabelEncoder()
prep_encoder = LabelEncoder()

X = verb_encoder.fit_transform(raw_df["Verb"])
y = prep_encoder.fit_transform(raw_df["Preposition"])

NUM_VERBS = len(verb_encoder.classes_)
POSSIBLE_OUTPUTS = len(prep_encoder.classes_)

class Model(nn.Module):
    def __init__(self, num_verbs, out_features=POSSIBLE_OUTPUTS):
        super().__init__()

        self.embedding = nn.Embedding(num_verbs, EMBEDDING_SIZE) # I tried to use IDs, but the model is dumb and thinks achten and anfangen are similar

        self.fc1 = nn.Linear(EMBEDDING_SIZE, LAYER_1_PARAMETERS)
        self.fc2 = nn.Linear(LAYER_1_PARAMETERS, LAYER_2_PARAMETERS)
        self.out = nn.Linear(LAYER_2_PARAMETERS, out_features)

    def forward(self, x):
        x = self.embedding(x)

        # F.relu is the function where it is 0 if x less or equal to 0, and x afterwards
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)
        
        return x
PrepositionGPT = Model(NUM_VERBS) # I think I'm funny

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_PERCENTAGE, random_state=RANDOM_SHUFFLE)

X_train = torch.LongTensor(X_train)
X_test = torch.LongTensor(X_test)
y_train = torch.LongTensor(y_train) # long = big int
y_test = torch.LongTensor(y_test)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(PrepositionGPT.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

# Encodes verbs and prepositions as integer IDs
def encode_data():
    df = pd.DataFrame({
        "Verb": X,
        "Preposition": y
    })

    df.to_csv("Data/Encoded Dataset.csv", index=False)

def train_model():
    Errors = [] # Losses, but I like the word errors more

    for i in range(GENERATIONS):
        PrepositionGPT.train()

        # Use this if you want to train on the entire dataset and make the """AI""" smart
        #predicted_preposition = PrepositionGPT(torch.LongTensor(X))
        #error = criterion(predicted_preposition, torch.LongTensor(y))

        # Use this if you want to make predictions using data it hasn't seen before
        predicted_preposition = PrepositionGPT(X_train)
        error = criterion(predicted_preposition, y_train)

        Errors.append(error.detach().numpy())

        if (i + 1) % 25 == 0:
            print(f"Generation: {i+1}; Error: {error.item():.4f}")

        optimizer.zero_grad() # Clear gradients between generations
        error.backward() # Backpropagation (dope chain rule here with partial derivatives)
        optimizer.step() # This is the actual learning part

    # Throw it a little test, to see how close the error is in practice to the one tested
    PrepositionGPT.eval()

    with torch.no_grad():
        y_eval = PrepositionGPT(X_test)
        predictions = y_eval.argmax(dim=1)

        error = criterion(y_eval, y_test)
        accuracy = (predictions == y_test).float().mean()

        print(f"Error in practice: {error.item()}")
        print(f"Accuracy: {accuracy.item() * 100}%")

    plt.figure()
    plt.plot(range(GENERATIONS), Errors)
    plt.title("Error during learning")
    plt.xlabel("Generations")
    plt.ylabel("Error")
    plt.savefig("Model/Errors.png", dpi=300, bbox_inches="tight")
    plt.close()

    torch.save(PrepositionGPT.state_dict(), "Model/PrepositionGPT.pt")

def import_model() -> Model:
    loaded = Model(NUM_VERBS)
    loaded.load_state_dict(
        torch.load(
            "Model/PrepositionGPT.pt",
            map_location="cpu",
            weights_only=True
        )
    )
    loaded.eval()
    return loaded

def test_model():
    Correct_answers = 0 # Guesses would be more accurate)

    PrepositionGPT.eval()
    with torch.no_grad():
        for i, data in enumerate(X_test):
            predicted_preposition = PrepositionGPT(data.unsqueeze(0))
            predicted_id = predicted_preposition.argmax(dim=1).item()

            print(
                f"Test {i+1}; "
                f"Verb: {get_verb_from_id(data.item())}; "
                f"Predicted: {get_preposition_from_id(predicted_id)}; "
                f"Actual value: {get_preposition_from_id(y_test[i].item())}"
            )

            if predicted_id == y_test[i].item():
                Correct_answers += 1

    print(f"Correct answers: {Correct_answers}/{len(X_test.tolist())}")

def get_verb_from_id(verb_id):
    return verb_encoder.inverse_transform([int(verb_id)])[0]

def get_preposition_from_id(preposition_id):
    return prep_encoder.inverse_transform([int(preposition_id)])[0]

def perform_specific_test():
    raw_verb = input("Give a German verb with a preposition: ").lower().strip()

    if raw_verb not in verb_encoder.classes_:
        print("This isn't a real verb or it isn't in the dataset).")
        return

    verb_id = verb_encoder.transform([raw_verb])[0]
    verb_tensor = torch.tensor([verb_id], dtype=torch.long)

    PrepositionGPT.eval()
    with torch.no_grad():
        raw_prediction = PrepositionGPT(verb_tensor)

        probabilities = F.softmax(raw_prediction, dim=1)

        prediction_id = raw_prediction.argmax(dim=1).item()
        predicted_preposition = get_preposition_from_id(prediction_id)

    actual_prepositions = raw_df.loc[
        raw_df["Verb"].str.lower().str.strip() == raw_verb,
        "Preposition"
    ].unique()

    print(
        f"\nPrepositionGPT predicts: {predicted_preposition}\n"
        f"The actual value(s): {', '.join(actual_prepositions)}"
    )

    if predicted_preposition in actual_prepositions:
        print("Correct prediction!")
    else:
        print("Incorrect prediction.")

    print("\nPredictions breakdown:")

    for i, probability in enumerate(probabilities[0]):
        print(
            f"{get_preposition_from_id(i)}: "
            f"{probability.item() * 100:.2f}%"
        )

#PrepositionGPT = import_model()
#encode_data()
#train_model()
#test_model()
#perform_specific_test()
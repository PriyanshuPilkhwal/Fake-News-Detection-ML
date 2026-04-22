# @Priyanshu Pilkhwal

from flask import Flask, render_template, request
import re
import nltk
import pickle
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

app = Flask(__name__, template_folder='./templates', static_folder='./static')

loaded_model = pickle.load(open("model.pkl", 'rb'))
tfidf_v = pickle.load(open("vector.pkl", 'rb'))
lemmatizer = WordNetLemmatizer()
stpwrds = list(stopwords.words('english'))

def fake_news_det(news):
    review = re.sub(r'[^a-zA-Z\s]', '', news)
    review = review.lower()
    review = nltk.word_tokenize(review)
    corpus = []
    for y in review:
        if y not in stpwrds:
            corpus.append(lemmatizer.lemmatize(y))
    input_data = [' '.join(corpus)]
    vectorized_input_data = tfidf_v.transform(input_data)
    prediction = loaded_model.predict(vectorized_input_data)
    print("DEBUG:", prediction)
    return prediction

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        message = request.form['news']
        pred = fake_news_det(message)
        if pred[0] == 1:
            res = "Prediction of the News : Looking Fake News 📰"
        else:
            res = "Prediction of the News : Looking Real News 📰"
        return render_template("prediction.html", prediction_text="{}".format(res))
    else:
        return render_template('prediction.html', prediction="Something went wrong")

if __name__ == '__main__':
    app.run(debug=True)
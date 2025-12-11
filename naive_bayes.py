from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

messages = [
    'congratulation ypu have won a free ticket!',
    'win cash now by replying to this SMS',
    'hello friend,how are you?',
    'dont forget our meeting at 3 PM.',
    'you have been selected for a free gift card!',
    'can we talk tomorrow?'
]

# label  : 1 =spam ,0 = not spam 
labels=[1,1,0,0,1,0]

# create pipeline  :text -> CountVectorizer -> naivebayes
model = make_pipeline(CountVectorizer(),MultinomialNB())

# train the model 
model.fit(messages,labels)

# test on new messages 
test_messages = [
    'want to grab dinner tonight?',
    'buy one get one free today only',
    'how is your day going?',
    'claim your reward now!'
]

predictions = model.predict (test_messages)

# show results
for msg,label in zip (test_messages,predictions):
    result = 'spam' if label == 1 else 'not spam'
    print(f"message:'{msg}'=>{result}")
Following PyTorch tutorial [Deploying PyTorch and Building a REST API using Flask](https://pytorch.org/tutorials/intermediate/flask_rest_api_tutorial.html), we can build a simple vision service.

Before putting it into production, we need to solve two issues:

- One request are served at a time, it is much slower compared to local batch prediction 
- It will cause cuda out-of-memory error on GPU when there are large concurrent requests

> **_NOTE:_** ServiceStreamer is a middleware for web service of machine learning applications. Queue requests from users are sampled into mini-batches. ServiceStreamer can significantly enhance the overall performance of the web server by improving GPU utilization.

Install Service-Streamer by running the following command:

```bash
pip install service_streamer 
```

In this part, we will add Service-Streamer to our Flask API server for boosting the overall performance of the system. 
All source code and benchmark scripts are here [example_vision](https://github.com/ShannonAI/service-streamer/tree/master/example_vision).

First, define `batch_prediction` function to handle batched images.

```python
def batch_prediction(image_bytes_batch):
    image_tensors = [transform_image(image_bytes=image_bytes) for image_bytes in image_bytes_batch]
    tensor = torch.cat(image_tensors).to(device)
    outputs = model.forward(tensor)
    _, y_hat = outputs.max(1)
    predicted_ids = y_hat.tolist()
    return [imagenet_class_index[str(i)] for i in predicted_ids]
```

Then update ``predict`` method and utilize service-streamer from user requests.   

```python

from flask import jsonify, request
from model import batch_prediction
from service_streamer import ThreadedStreamer

streamer = ThreadedStreamer(batch_prediction, batch_size=64)
 
@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        file = request.files['file']
        img_bytes = file.read()
        class_id, class_name = streamer.predict([img_bytes])[0]
        return jsonify({'class_id': class_id, 'class_name': class_name})
```

Start your server as before. And also you can do api benchmark test with `wrk`:

```bash
./wrk -t 2 -c 128 -d 20s --timeout=20s -s file.lua http://127.0.0.1:5005/predict
```

from paddleocr import TextDetection
model = TextDetection(model_name="PP-OCRv6_medium_det", engine="transformers")
output = model.predict(input="3ul2Rq4Sk5Cn-l69D695U.png", batch_size=1)
for res in output:
    res.print()
    res.save_to_img(save_path="./output/")
    res.save_to_json(save_path="./output/res.json")

Place sample inspection images here.

Expected optional fine-tuning CSV/JSONL format:

JSONL:
{"image":"/path/to/image1.jpg","text":"a small scratch near the edge","label":"scratch"}
{"image":"/path/to/image2.jpg","text":"normal clean surface","label":"normal"}

Optional external CV detector JSON format:
[
  {"label":"scratch","score":0.91,"bbox":[100,50,180,90],"mask":null},
  {"label":"particle","score":0.76,"bbox":[300,210,325,235],"mask":null}
]

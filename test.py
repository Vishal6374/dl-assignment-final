import requests

with open(r"D:\AI & DS Practices\dl-assignemnt-final\PlantVillage\Pepper__bell___Bacterial_spot\0a0dbf1f-1131-496f-b337-169ec6693e6f___NREC_B.Spot 9241.JPG", "rb") as f:
    r = requests.post(
        "http://192.168.27.227:5000/predict",
        data=f.read(),
        headers={"Content-Type": "image/jpeg"}
    )

print(r.text)
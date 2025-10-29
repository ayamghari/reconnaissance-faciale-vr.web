from flask import Flask, render_template, request, jsonify
import os
import cv2
from PIL import Image
import numpy as np
from datetime import datetime
import base64

app = Flask(__name__)

# Configurations générales
users_file = "users.txt"
data_dir = "data"
classifier_file = "classifier.xml"
attendance_dir = "attendances"
confidence_threshold = 70  # Seuil confiance

# Initialiser les répertoires
if not os.path.exists(data_dir):
    os.makedirs(data_dir)
if not os.path.exists(attendance_dir):
    os.makedirs(attendance_dir)

# Charger les utilisateurs depuis un fichier
def load_users(users_file):
    try:
        with open(users_file, 'r') as f:
            return {int(line.split(':')[0]): line.split(':')[1].strip()
                    for line in f.readlines() if line.strip() and ':' in line}
    except FileNotFoundError:
        return {}

# Enregistrer les utilisateurs dans un fichier
def save_users(users, file_path):
    try:
        with open(file_path, 'w') as f:
            for id, name in users.items():
                f.write(f"{id}:{name}\n")
    except Exception as e:
        return False
    return True

# Enregistrer la présence dans un fichier journal
def log_attendance(user_name):
    today_date = datetime.now().strftime("%Y-%m-%d")
    file_path = os.path.join(attendance_dir, f"{today_date}.txt")

    try:
        if os.path.exists(file_path):
            with open(file_path, 'r') as f:
                logged_users = {line.split('|')[0].strip() for line in f.readlines()}
        else:
            logged_users = set()
            with open(file_path, 'w') as f:
                f.write(f"Date: {today_date}\n")

        if user_name not in logged_users:
            with open(file_path, 'a') as f:
                timestamp = datetime.now().strftime("%H:%M:%S")
                f.write(f"{user_name} | {timestamp}\n")
            return True
        else:
            return False
    except Exception as e:
        return False

# Charger le classificateur une seule fois au démarrage
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
clf = cv2.face.LBPHFaceRecognizer_create()
if os.path.exists(classifier_file):
    clf.read(classifier_file)

# Route pour la page d'accueil
@app.route('/')
def index():
    return render_template('index.html')

# Route pour ajouter un utilisateur
@app.route('/add_user', methods=['POST'])
def add_user():
    name = request.form.get('name')
    if not name:
        return jsonify({"status": "error", "message": "Veuillez entrer votre nom!"})

    users = load_users(users_file)
    if name in users.values():
        return jsonify({"status": "error", "message": f"L'utilisateur '{name}' existe déjà."})

    new_id = max(users.keys(), default=-1) + 1
    users[new_id] = name
    if not save_users(users, users_file):
        return jsonify({"status": "error", "message": "Impossible d'enregistrer les utilisateurs."})

    user_folder = os.path.join(data_dir, name)
    if not os.path.exists(user_folder):
        os.makedirs(user_folder)

    return jsonify({"status": "success", "message": f"Utilisateur '{name}' ajouté avec succès."})

# Route pour capturer des photos
@app.route('/capture_photos', methods=['POST'])
def capture_photos():
    user_name = request.form.get('name')
    if not user_name:
        return jsonify({"status": "error", "message": "Veuillez entrer votre nom!"})

    user_folder = os.path.join(data_dir, user_name)
    if not os.path.exists(user_folder):
        os.makedirs(user_folder)

    try:
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        if not cap.isOpened():
            return jsonify({"status": "error", "message": "Impossible d'accéder à la caméra."})

        count = 0
        num_photos = 150
        while count < num_photos:
            ret, frame = cap.read()
            if not ret:
                return jsonify({"status": "error", "message": "Impossible de lire la vidéo."})

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_classifier.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(100, 100))

            for (x, y, w, h) in faces:
                cropped_face = gray[y:y + h, x:x + w]
                file_name = os.path.join(user_folder, f"user.{user_name}.{count + 1}.jpg")
                cv2.imwrite(file_name, cropped_face)
                count += 1

                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(frame, f"Photo {count}/{num_photos}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow("Capture de photos", frame)
            if cv2.waitKey(1) == 13:  # Quitter avec Entrée
                break

        cap.release()
        cv2.destroyAllWindows()
        return jsonify({"status": "success", "message": f"Capture terminée de {count} photos sauvegardées pour '{user_name}'."})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

# Route pour entraîner le modèle
@app.route('/train_classifier', methods=['POST'])
def train_classifier():
    users = load_users(users_file)
    path = [os.path.join(root, file) for root, _, files in os.walk(data_dir) for file in files if file.endswith('.jpg')]
    faces, ids = [], []

    for image in path:
        img = Image.open(image).convert('L')
        image_np = np.array(img, 'uint8')
        resized_face = cv2.resize(image_np, (100, 100))

        folder_name = os.path.split(os.path.dirname(image))[1]
        user_id = next((id for id, name in users.items() if name == folder_name), None)

        if user_id is None:
            user_id = max(users.keys(), default=-1) + 1
            users[user_id] = folder_name

        ids.append(user_id)
        faces.append(resized_face)

    if not save_users(users, users_file):
        return jsonify({"status": "error", "message": "Impossible d'enregistrer les utilisateurs."})

    if not faces:
        return jsonify({"status": "error", "message": "Aucun visage trouvé dans les données."})

    clf.train(faces, np.array(ids))
    clf.write(classifier_file)
    return jsonify({"status": "success", "message": "Classificateur entraîné et enregistré sous 'classifier.xml'."})

# Route pour la reconnaissance faciale
@app.route('/facial_recognition', methods=['POST'])
def facial_recognition():
    if not os.path.exists(classifier_file):
        return jsonify({"status": "error", "message": "Aucun classificateur trouvé.", "name": "Inconnu"})

    try:
        users = load_users(users_file)
        data = request.json
        image_data = data['image'].split(",")[1]
        image_bytes = base64.b64decode(image_data)
        image_np = np.frombuffer(image_bytes, dtype=np.uint8)
        frame = cv2.imdecode(image_np, cv2.IMREAD_COLOR)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Détection uniquement des visages proches
        faces = face_classifier.detectMultiScale(
            gray,
            scaleFactor=1.2,
            minNeighbors=6,
            minSize=(100, 100)  # Filtre les visages éloignés
        )

        if len(faces) == 0:
            return jsonify({"status": "none", "message": "", "name": ""})

        for (x, y, w, h) in faces:
            id, pred = clf.predict(gray[y:y + h, x:x + w])

            # Nouvelle logique avec seuil à 70
            if pred < confidence_threshold:
                name = users.get(int(id), "Inconnu")
                if name != "Inconnu":
                    log_result = log_attendance(name)
                    return jsonify({
                        "status": "success" if log_result else "info",
                        "message": f"{name}, présence {'enregistrée' if log_result else 'déjà prise pour aujourd\'hui '}.",
                        "name": name,
                        "face_coords": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
                    })

            # Si seuil dépassé OU utilisateur inconnu
            return jsonify({
                "status": "error",
                "message": "Inconnu",
                "name": "Inconnu",
                "face_coords": {"x": int(x), "y": int(y), "w": int(w), "h": int(h)}
            })

    except Exception as e:
        print(f"Erreur : {str(e)}")
        return jsonify({"status": "error", "message": str(e), "name": "Inconnu"})


if __name__ == '__main__':
    app.run(debug=True)
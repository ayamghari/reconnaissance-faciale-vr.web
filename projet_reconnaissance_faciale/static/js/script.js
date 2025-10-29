// Gestion des autres boutons
document.getElementById('addUserForm').addEventListener('submit', function (e) {
    e.preventDefault();
    const formData = new FormData(this);
    fetch('/add_user', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        const messageElement = document.getElementById('message');
        messageElement.textContent = data.message;
        messageElement.className = data.status === "success" ? "success" : "error";
    })
    .catch(error => {
        console.error('Error:', error);
    });
});

document.getElementById('capturePhotosForm').addEventListener('submit', function (e) {
    e.preventDefault();
    const formData = new FormData(this);
    fetch('/capture_photos', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        const messageElement = document.getElementById('message');
        messageElement.textContent = data.message;
        messageElement.className = data.status === "success" ? "success" : "error";
    })
    .catch(error => {
        console.error('Error:', error);
    });
});

document.getElementById('trainClassifierForm').addEventListener('submit', function (e) {
    e.preventDefault();
    fetch('/train_classifier', {
        method: 'POST'
    })
    .then(response => response.json())
    .then(data => {
        const messageElement = document.getElementById('message');
        messageElement.textContent = data.message;
        messageElement.className = data.status === "success" ? "success" : "error";
    })
    .catch(error => {
        console.error('Error:', error);
    });
});

// script.js

// Éléments du DOM
const video = document.getElementById('webcam');
const canvas = document.getElementById('canvas');
const messageElement = document.getElementById('message');
const facialRecognitionForm = document.getElementById('facialRecognitionForm');
const stopRecognitionButton = document.getElementById('stopRecognition');

// Variables globales
let stream = null;
let interval = null;
let detectedUsers = []; // Liste des utilisateurs détectés

// Masquer le bouton d'arrêt par défaut
stopRecognitionButton.style.display = 'none';

// Démarrer la caméra
async function startWebcam() {
    try {
        stream = await navigator.mediaDevices.getUserMedia({ video: true });
        video.srcObject = stream;
        video.style.display = 'block';
    } catch (err) {
        messageElement.textContent = "Erreur : Impossible d'accéder à la caméra.";
        messageElement.className = "error";
        return false;
    }
    return true;
}

// Capturer une image et l'envoyer au serveur
function captureAndSendImage() {
    const context = canvas.getContext('2d');
    canvas.width = 320; // Réduire la largeur
    canvas.height = 240; // Réduire la hauteur
    context.drawImage(video, 0, 0, canvas.width, canvas.height);

    // Convertir l'image en base64
    const imageData = canvas.toDataURL('image/jpeg');

    // Envoyer l'image au serveur
    fetch('/facial_recognition', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({ image: imageData }),
    })
    .then(response => response.json())
    .then(data => {
        const context = canvas.getContext('2d');
        context.clearRect(0, 0, canvas.width, canvas.height); // Effacer le canvas
        context.drawImage(video, 0, 0, canvas.width, canvas.height); // Redessiner la vidéo

        if (data.status === "success" || data.status === "info") {
            // Dessiner un contour vert autour du visage détecté
            const face = data.face_coords;
            context.strokeStyle = "green";
            context.lineWidth = 2;
            context.strokeRect(face.x, face.y, face.w, face.h);

            // Afficher le nom de l'utilisateur
            context.fillStyle = "green";
            context.font = "16px Arial";
            context.fillText(data.name, face.x, face.y - 10);

            // Afficher un message de présence
            messageElement.textContent = data.message;
            messageElement.className = data.status === "success" ? "success" : "info";
        } else if (data.status === "error") {
            // Dessiner un contour rouge autour du visage détecté
            const face = data.face_coords;
            context.strokeStyle = "red";
            context.lineWidth = 2;
            context.strokeRect(face.x, face.y, face.w, face.h);

            // Afficher "Inconnu"
            messageElement.textContent = "Inconnu";
            messageElement.className = "error";
        } else if (data.status === "none") {
            // Si aucun visage n'est détecté, ne rien afficher
            messageElement.textContent = "";
            messageElement.className = "";
        }
    })
    .catch(error => {
        console.error('Erreur :', error);
        messageElement.textContent = "Erreur lors de la communication avec le serveur.";
        messageElement.className = "error";
    });
}

// Démarrer la reconnaissance faciale
facialRecognitionForm.addEventListener('submit', async function (e) {
    e.preventDefault();
    const cameraStarted = await startWebcam();
    if (!cameraStarted) return;

    interval = setInterval(captureAndSendImage, 500); // Envoyer des images toutes les 500 ms
    messageElement.textContent = "Reconnaissance faciale en cours...";
    messageElement.className = "info";
    stopRecognitionButton.style.display = 'block'; // Afficher le bouton d'arrêt
});

// Arrêter la reconnaissance faciale
function stopRecognition() {
    if (interval) {
        clearInterval(interval);
        interval = null;
    }
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
        video.style.display = 'none';
    }
    // Afficher uniquement le message d'arrêt
    messageElement.textContent = "Reconnaissance faciale arrêtée.";
    messageElement.className = "info";
    stopRecognitionButton.style.display = 'none'; // Masquer le bouton d'arrêt

    // Effacer le canvas et le message précédent
    const context = canvas.getContext('2d');
    context.clearRect(0, 0, canvas.width, canvas.height); // Effacer le canvas
}

// Bouton pour arrêter manuellement la reconnaissance
stopRecognitionButton.addEventListener('click', stopRecognition);
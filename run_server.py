#!/usr/bin/env python3
"""
Rasa Server Launcher for Lab-I Chatbot
This script trains and runs the Rasa chatbot server with REST API enabled
"""

import os
import subprocess
import sys

# Check that the `rasa` package is importable and provide a helpful message if not.
try:
    import rasa  # type: ignore
except Exception:
    print("\n❗ Le package 'rasa' n'est pas installé dans cet environnement.")
    print("Installez les dépendances avec :\n    pip install -r requirements.txt\n")
    sys.exit(1)

def main():
    print("🚀 Démarrage du serveur Rasa Lab-I...")
    print("-" * 50)
    
    # Get the directory where this script is located
    script_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Model path
    model_path = os.path.join(script_dir, "models")
    
    # Check if we need to train the model
    models_exist = any(f.endswith('.tar.gz') for f in os.listdir(model_path)) if os.path.exists(model_path) else False
    
    if not models_exist:
        print("📚 Entraînement du modèle Rasa...")
        train_cmd = [
            sys.executable, "-m", "rasa", "train",
            "-c", os.path.join(script_dir, "config.yml"),
            "-d", os.path.join(script_dir, "domain.yml"),
            "--data", os.path.join(script_dir, "data"),
            "--out", model_path
        ]
        
        try:
            subprocess.run(train_cmd, check=True)
            print("✅ Modèle entraîné avec succès!")
        except subprocess.CalledProcessError as e:
            print(f"❌ Erreur lors de l'entraînement: {e}")
            sys.exit(1)
    else:
        print("✅ Modèle existant trouvé, passage au démarrage du serveur...")
    
    print("\n📡 Démarrage du serveur Rasa...")
    print("-" * 50)
    print("Le serveur sera disponible à: http://localhost:5005")
    print("API REST endpoint: http://localhost:5005/webhooks/rest/webhook")
    print("Appuyez sur Ctrl+C pour arrêter le serveur\n")
    
    # Run Rasa server
    rasa_cmd = [
        sys.executable, "-m", "rasa", "run",
        "-m", model_path,
        "--enable-api",
        "--cors", "*",
        "--debug"
    ]
    
    try:
        subprocess.run(rasa_cmd)
    except KeyboardInterrupt:
        print("\n\n👋 Serveur arrêté.")
        sys.exit(0)

if __name__ == "__main__":
    main()

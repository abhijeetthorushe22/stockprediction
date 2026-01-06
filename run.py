"""
Simple script to run the Flask application
"""

from app import app
from config import Config

if __name__ == '__main__':
    print(f"Starting Flask server...")
    print(f"Server will be available at http://{Config.FLASK_HOST}:{Config.FLASK_PORT}")
    print(f"Open your browser and navigate to http://localhost:{Config.FLASK_PORT}")
    app.run(host=Config.FLASK_HOST, port=Config.FLASK_PORT, debug=Config.FLASK_DEBUG)





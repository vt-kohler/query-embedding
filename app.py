import os
from flask import Flask, jsonify
from sentence_transformers import SentenceTransformer

import certifi
print(certifi.where())


MODEL_NAME = os.getenv('EMBEDDING_MODEL_NAME', 'all-MiniLM-L6-v2')
print(f"Loading model: {MODEL_NAME}")
model = SentenceTransformer(MODEL_NAME)

def create_app():
    app = Flask(__name__)

    @app.route('/health')
    def health():
        return jsonify({'status': 'ok', 'model': MODEL_NAME}),200
    
    @app.get('/embedding/<path:query>')
    def embedding(query):
        vector = model.encode(query,normalize_embeddings=False).tolist()
        
        return jsonify({
            'query': query,
            'model': MODEL_NAME,
            'dimension': len(vector),
            'embedding': vector
            }),200
    
    @app.errorhandler(404)
    def not_found(error):
        return jsonify({'error': 'Not found'}), 404 
    
    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({'error': 'Internal server error'}), 500

    return app

app = create_app()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.getenv('PORT', 5000)),debug=False)
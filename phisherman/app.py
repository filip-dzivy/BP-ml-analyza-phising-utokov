from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd
import json
import os
import traceback
from feature_extractor import FeatureExtractor

app = Flask(__name__)

@app.after_request
def add_cors(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type'
    response.headers['Access-Control-Allow-Methods'] = 'GET, POST, OPTIONS'
    return response

MODELS_DIR = os.path.join(os.path.dirname(__file__), 'models')

MODEL_REGISTRY = {
    'rf':  {'name': 'Random Forest',       'file': 'rf_model.pkl',  'meta': 'rf_meta.json'},
    'lr':  {'name': 'Logistic Regression', 'file': 'lr_model.pkl',  'meta': 'lr_meta.json'},
    'dt':  {'name': 'Decision Tree',       'file': 'dt_model.pkl',  'meta': 'dt_meta.json'},
    'xgb': {'name': 'XGBoost',             'file': 'xgb_model.pkl', 'meta': 'xgb_meta.json'},
}

loaded_models = {}   # key → {'estimator', 'features', 'metrics', 'name', 'cv_metrics'}
current_key   = 'rf'

def _load_model(key):
    cfg = MODEL_REGISTRY[key]
    pkl  = os.path.join(MODELS_DIR, cfg['file'])
    meta = os.path.join(MODELS_DIR, cfg['meta'])
    if not os.path.exists(pkl):
        return False
    try:
        estimator = joblib.load(pkl)
        with open(meta) as f:
            m = json.load(f)
        loaded_models[key] = {
            'estimator':  estimator,
            'features':   m['features'],
            'metrics':    m.get('test_metrics', m.get('metrics', {})),
            'cv_metrics': m.get('cv_metrics', {}),
            'name':       m.get('name', cfg['name']),
            'n_features': m.get('n_features', len(m['features'])),
        }
        return True
    except Exception as e:
        print(f'[WARN] Nepodarilo sa načítať {key}: {e}')
        return False

# Načítaj všetky dostupné modely
for k in MODEL_REGISTRY:
    ok = _load_model(k)
    if ok:
        print(f'[OK] Model načítaný: {k} ({loaded_models[k]["name"]})')

# Nastav default model
if current_key not in loaded_models:
    current_key = next(iter(loaded_models), None)

extractor = FeatureExtractor(timeout=5)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/api/models', methods=['GET'])
def list_models():
    result = {}
    for key, cfg in MODEL_REGISTRY.items():
        if key in loaded_models:
            m = loaded_models[key]
            result[key] = {
                'name':       m['name'],
                'loaded':     True,
                'n_features': m['n_features'],
                'metrics':    m['metrics'],
                'cv_metrics': m['cv_metrics'],
            }
        else:
            result[key] = {'name': cfg['name'], 'loaded': False}
    return jsonify({'models': result, 'active': current_key})


@app.route('/api/models/switch', methods=['POST', 'OPTIONS'])
def switch_model():
    if request.method == 'OPTIONS':
        return '', 204
    global current_key
    data = request.get_json(force=True) or {}
    key  = data.get('model', '').strip()
    if key not in MODEL_REGISTRY:
        return jsonify({'success': False, 'error': f'Neznámy model: {key}'}), 400
    if key not in loaded_models:
        return jsonify({'success': False, 'error': f'Model {key} nie je načítaný'}), 404
    current_key = key
    return jsonify({
        'success': True,
        'active':  current_key,
        'name':    loaded_models[current_key]['name'],
    })


@app.route('/api/check', methods=['POST', 'OPTIONS'])
def check_url():
    if request.method == 'OPTIONS':
        return '', 204

    try:
        data = request.get_json(force=True)
        url  = (data or {}).get('url', '').strip()

        if not url:
            return jsonify({'success': False, 'error': 'URL je povinná'}), 400
        if not (url.startswith('http://') or url.startswith('https://')):
            url = 'https://' + url
        if not loaded_models:
            return jsonify({'success': False, 'error': 'Žiadny model nie je načítaný'}), 500

        m_entry   = loaded_models[current_key]
        estimator = m_entry['estimator']
        features  = extractor.extract_features(url)

        row = {col: features.get(col, 0) for col in m_entry['features']}
        df  = pd.DataFrame([row])

        pred    = int(estimator.predict(df)[0])
        proba   = estimator.predict_proba(df)[0]
        ph_prob = float(proba[1])

        if ph_prob < 0.35:
            risk = 'low'
        elif ph_prob < 0.65:
            risk = 'medium'
        else:
            risk = 'high'

        return jsonify({
            'success':                True,
            'url':                    url,
            'active_model':           current_key,
            'active_model_name':      m_entry['name'],
            'is_phishing':            bool(pred),
            'verdict':                'PHISHING' if pred else 'LEGITIMATE',
            'risk_level':             risk,
            'phishing_probability':   ph_prob,
            'legitimate_probability': float(proba[0]),
            'confidence':             float(proba[pred]),
            'signals':                _get_signals(features, url),
            'features': {
                'url_length':        features.get('len_url', 0),
                'len_domain':        features.get('len_domain', 0),
                'url_slash':         features.get('url_slash', 0),
                'domain_hyphen':     features.get('domain_hyphen', 0),
                'url_digits':        features.get('url_digits', 0),
                'num_subdomains':    features.get('num_subdomains', 0),
                'is_https':          features.get('is_https', 0),
                'has_ip':            features.get('domain_is_ip', 0),
                'is_shortened':      features.get('is_shortened', 0),
                'has_at':            features.get('url_at', 0),
                'has_email_in_url':  features.get('has_email', 0),
                'has_brand_keyword': features.get('has_brand_keyword', 0),
                'has_suspicious_kw': features.get('has_suspicious_keyword', 0),
                'has_port':          features.get('has_port', 0),
                'dns_a_count':       features.get('dns_a_count', 0),
                'dns_ns_count':      features.get('dns_ns_count', 0),
                'dns_mx_count':      features.get('dns_mx_count', 0),
                'dns_has_spf':       features.get('dns_has_spf', 0),
                'tls_valid':         features.get('tls_valid', 0),
            },
        })

    except Exception as e:
        traceback.print_exc()
        return jsonify({'success': False, 'error': str(e)}), 500


def _get_signals(features, url):
    signals = []
    if features.get('domain_is_ip', 0):
        signals.append({'type': 'danger',  'text': 'IP adresa namiesto domény'})
    if features.get('url_at', 0):
        signals.append({'type': 'danger',  'text': 'Znak @ v URL (phishing trik)'})
    if features.get('has_email', 0):
        signals.append({'type': 'danger',  'text': 'Email adresa v URL'})
    if features.get('is_shortened', 0):
        signals.append({'type': 'warning', 'text': 'Skrátená URL'})
    if features.get('len_url', 0) > 75:
        signals.append({'type': 'warning', 'text': f'Dlhá URL ({features["len_url"]} znakov)'})
    if features.get('domain_hyphen', 0) > 2:
        signals.append({'type': 'warning', 'text': 'Veľa pomlčiek v doméne'})
    if features.get('has_brand_keyword', 0) and not features.get('tls_valid', 0):
        signals.append({'type': 'danger',  'text': 'Značka v URL bez platného TLS'})
    if features.get('has_suspicious_keyword', 0):
        signals.append({'type': 'warning', 'text': 'Podozrivé kľúčové slovo (login, verify...)'})
    if not features.get('is_https', 0):
        signals.append({'type': 'warning', 'text': 'Nepoužíva HTTPS'})
    if features.get('dns_a_count', 0) == 0:
        signals.append({'type': 'danger',  'text': 'Doména nemá DNS A záznam'})
    if features.get('tls_valid', 0) == 0 and features.get('is_https', 0):
        signals.append({'type': 'warning', 'text': 'HTTPS bez platného certifikátu'})
    return signals


@app.route('/api/stats')
def stats():
    if not loaded_models or current_key not in loaded_models:
        return jsonify({'model_loaded': False})
    m = loaded_models[current_key]
    mt = m['metrics']
    return jsonify({
        'model_loaded':   True,
        'active_model':   current_key,
        'model_name':     m['name'],
        'n_features':     m['n_features'],
        'algorithm':      m['name'],
        'accuracy':       f"{mt.get('accuracy', 0)*100:.1f}%",
        'f1':             f"{mt.get('f1', 0)*100:.1f}%",
        'roc_auc':        f"{mt.get('roc_auc', 0)*100:.1f}%",
        'precision':      f"{mt.get('precision', 0)*100:.1f}%",
        'recall':         f"{mt.get('recall', 0)*100:.1f}%",
        'fpr':            f"{mt.get('fpr', 0)*100:.2f}%",
    })


@app.route('/health')
def health():
    return jsonify({'status': 'ok', 'models_loaded': list(loaded_models.keys()), 'active': current_key})


if __name__ == '__main__':
    print('=' * 55)
    print('  PHISHERMAN v4 – Phishing Detection System')
    print('=' * 55)
    print(f'  Načítané modely : {list(loaded_models.keys())}')
    print(f'  Aktívny model   : {current_key}')
    print(f'  URL             : http://localhost:5000')
    print('=' * 55)
    app.run(debug=True, host='0.0.0.0', port=5000)

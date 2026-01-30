from flask import Flask, render_template, jsonify
import subprocess
import sys
import os

app = Flask(__name__)


@app.route('/')
def index():
    """显示主页面"""
    return render_template('index.html')


@app.route('/run-project', methods=['POST'])
def run_project():
    """运行project.py文件"""
    try:
        project_path = os.path.join(os.path.dirname(__file__), 'project.py')

        # 增加超时时间到120秒
        result = subprocess.run(
            [sys.executable, project_path],
            capture_output=True,
            text=True,
            timeout=500  # 增加到120秒
        )

        return jsonify({
            'success': result.returncode == 0,
            'output': result.stdout,
            'error': result.stderr,
            'return_code': result.returncode
        })

    except subprocess.TimeoutExpired:
        return jsonify({
            'success': False,
            'error': '程序运行超时（120秒）',
            'output': '',
            'return_code': -1
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'output': '',
            'return_code': -1
        })

if __name__ == '__main__':
    app.run(debug=True, port=5000)
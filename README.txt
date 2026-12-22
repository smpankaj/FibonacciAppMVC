jQuery + FastAPI sample

Files:
  main.py             FastAPI app: serves the page and provides the API endpoint
  myfile.py           Contains myFunc()
  static/index.html   Browser page
  static/script.js    jQuery button-click handler
  requirements.txt    Python dependencies

Run on Windows (Command Prompt):

1. Open Command Prompt in this folder.
2. (Optional) Create and activate a virtual environment:
     py -3.13 -m venv .venv
     .venv\Scripts\activate

3. Install dependencies:
     python -m pip install -r requirements.txt

4. Start the server:
     python -m uvicorn main:app --reload

5. Open this URL in your browser:
     http://127.0.0.1:8000/

Click "Call myFunc()". The result appears on the page, and the Python
terminal prints a message.

Notes:
- Keep the terminal window open while using the app.
- jQuery is loaded from the jQuery CDN, so the browser needs internet access.
- If your organization's Device Guard policy blocks Python or package
  installation, ask your IT administrator to approve the required tools.

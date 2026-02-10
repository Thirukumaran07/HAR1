import time
import os
import platform
import threading
import smtplib
from email.mime.text import MIMEText
from database import log_alert, init_db

# --- CONFIGURATION (Placeholders) ---
SMTP_SERVER = "smtp.gmail.com"
SMTP_PORT = 587
EMAIL_SENDER = "admin@har-system.com"
EMAIL_PASSWORD = "placeholder_password"
EMAIL_RECEIVERS = ["admin@example.com"]

TELEGRAM_BOT_TOKEN = "placeholder_token"
TELEGRAM_CHAT_ID = "placeholder_chat_id"

class NotificationService:
    @staticmethod
    def send_email(subject, body):
        def _send():
            try:
                # Mocking email sending for POC to avoid blocking or crashing
                # In real prod:
                # server = smtplib.SMTP(SMTP_SERVER, SMTP_PORT)
                # server.starttls()
                # server.login(EMAIL_SENDER, EMAIL_PASSWORD)
                # msg = MIMEText(body)
                # msg['Subject'] = subject
                # server.sendmail(EMAIL_SENDER, EMAIL_RECEIVERS, msg.as_string())
                # server.quit()
                print(f"[Async] Email sent: {subject}")
            except Exception as e:
                print(f"[Async] Email failed: {e}")
        
        threading.Thread(target=_send, daemon=True).start()

    @staticmethod
    def send_telegram(message):
        def _send():
            try:
                # Mocking Telegram
                # url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
                # data = {"chat_id": TELEGRAM_CHAT_ID, "text": message}
                # requests.post(url, data=data) 
                print(f"[Async] Telegram sent: {message}")
            except Exception as e:
                print(f"[Async] Telegram failed: {e}")
        
        threading.Thread(target=_send, daemon=True).start()

class AlertManager:
    def __init__(self):
        # Initialize DB on start
        init_db()
        
        self.last_alert_times = {} # {alert_type_key: timestamp}
        self.ALERT_COOLDOWN = 5.0 
        
    def evaluate_severity(self, risk_score):
        if risk_score >= 80:
            return "HIGH"
        elif risk_score >= 50:
            return "MEDIUM"
        else:
            return "LOW"

    def trigger(self, alert_data):
        """
        Trigger an alert if cooldown has passed.
        alert_data: dict {'type': str, 'score': int, 'msg': str}
        """
        alert_type = alert_data.get('type', 'Unknown')
        risk_score = alert_data.get('score', 0)
        message = alert_data.get('msg', 'Unknown Alert')
        
        current_time = time.time()
        
        # Check Cooldown
        if alert_type in self.last_alert_times:
            if current_time - self.last_alert_times[alert_type] < self.ALERT_COOLDOWN:
                return # Skip
                
        severity = self.evaluate_severity(risk_score)
        
        # Mapped Level for DB (CRITICAL/WARNING/INFO)
        db_level = "INFO"
        if severity == "HIGH": db_level = "CRITICAL"
        elif severity == "MEDIUM": db_level = "WARNING"
        
        print(f"!!! ALERT [{severity}] ({risk_score}): {message} !!!")
        
        # Log to DB
        log_alert(db_level, alert_type, message, risk_score, severity)
        self.last_alert_times[alert_type] = current_time
        
        # Notifications
        if severity in ["HIGH", "MEDIUM"]:
            self._play_sound()
            NotificationService.send_telegram(f"🚨 {severity} ALERT: {message}")
            
        if severity == "HIGH":
            NotificationService.send_email(f"CRITICAL HAR ALERT: {alert_type}", 
                                         f"Time: {time.ctime()}\nMessage: {message}\nScore: {risk_score}")

    def _play_sound(self):
        """Play a system notification sound."""
        try:
            if platform.system() == "Darwin": # macOS
                os.system("afplay /System/Library/Sounds/Glass.aiff &")
        except Exception as e:
            print(f"Error playing sound: {e}")

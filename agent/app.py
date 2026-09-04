import time
import requests
import json
import subprocess

TARGET_URL = "http://localhost:8081/api/v1/status"

def check_infrastructure():
    print(f"[MONITOR] Checking service status at {TARGET_URL}...")
    try:
        response = requests.get(TARGET_URL, timeout=3)
        status_code = response.status_code
        body = response.text
    except Exception as e:
        status_code = 500
        body = str(e)
        
    return {
        "timestamp": int(time.time()),
        "target_url": TARGET_URL,
        "status_code": status_code,
        "response_body": body,
        "nginx_process": "RUNNING"
    }

def consult_local_ai_layer(metrics):
    print("[AI LAYER] Analyzing infrastructure metrics...")
    time.sleep(1.5) # Simulate LLM API latency
    
    # Mocking the ideal JSON response expected from Gemini 2.5 API
    if metrics["status_code"] == 502:
        simulated_response = {
            "status": "ANOMALY",
            "action": "fix_nginx_config",
            "reason": "HTTP 502 detected. Nginx is running but returned Bad Gateway. Misconfigured route suspected."
        }
    else:
        simulated_response = {
            "status": "OK",
            "action": "none",
            "reason": "Infrastructure is healthy."
        }
        
    return json.dumps(simulated_response)

def execute_remediation(action):
    print(f"[HEALING] Received action command from AI: {action}")
    
    # SECURITY LAYER: Strict command Whitelist execution
    if action == "fix_nginx_config":
        print("[EXECUTE] White-list validated! Initiating hot-fix for Nginx default.conf inside Docker...")
        
        # Hot-fix execution: programmatic overwrite of the broken route with immediate Nginx reload
        fix_command = (
            "docker exec mock-web-service /bin/sh -c "
            "\"echo 'server { listen 80; location / { return 200 \\\"OK - Infrastructure Successfully Restored by AI Agent\\\"; } }' "
            "> /etc/nginx/conf.d/default.conf && nginx -s reload\""
        )
        
        try:
            # Execute systemic container shell routine via Python subprocess
            subprocess.run(fix_command, shell=True, check=True)
            print("[SUCCESS] Infrastructure hot-fix applied. Nginx configuration reloaded successfully!")
        except Exception as e:
            print(f"[ERROR] Failed to execute healing command: {e}")
            
    elif action == "restart_nginx":
        print("[EXECUTE] Restarting container...")
        subprocess.run("docker restart mock-web-service", shell=True)
    else:
        print("[HEALING] No action required or unknown command.")

if __name__ == "__main__":
    print("?? Autonomous DevOps Agent (Self-Healing Mode) started.\n")
    
    # STEP 1: Telemetry & Monitoring Collection
    metrics = check_infrastructure()
    print(f"[INFO] Metrics:\n{json.dumps(metrics, indent=2)}")
    
    # STEP 2: Intent Analysis & AI Diagnostics Trigger
    if metrics["status_code"] == 502:
        print("\n[WARN] Infrastructure fault detected (HTTP 502)!")
        ai_decision_str = consult_local_ai_layer(metrics)
        print(f"[AI DECISION RECEIVED]:\n{ai_decision_str}\n")
        
        # Parse decision object
        ai_decision = json.loads(ai_decision_str)
        
        # STEP 3: Automated Infrastructure Remediation
        execute_remediation(ai_decision["action"])
        
        # STEP 4: Post-Healing Verification Routine
        print("\n[MONITOR] Running post-healing verification check...")
        time.sleep(2)
        final_metrics = check_infrastructure()
        print(f"[FINAL STATUS]: HTTP {final_metrics['status_code']} - {final_metrics['response_body']}")
"""First-person Minecraft RL monitoring HUD (display only; not a reward source).

Frame inputs must be RGB numpy arrays (VisionMinecraftEnv uses RGB).
The AffordanceMap is a heuristic directional map, NOT detected on-screen objects.
"""
from collections import deque
import math
import cv2
import numpy as np
from affordance_map import AffordanceMap

class AffordanceMonitor:
    def __init__(self, fpv_width=720, fpv_height=450, side_width=360, history_size=180):
        self.w, self.h, self.side = fpv_width, fpv_height, side_width
        self.affordance = AffordanceMap(width=220, height=220)
        self.frame = None
        self.raw = {}
        self.action = "NONE"
        self.reward = 0.0
        self.total_reward = 0.0
        self.step = 0
        self.history = deque(maxlen=history_size)
        self.last_episode = None
        self.window_name = "Minecraft RL | FPV + Diagnostics"
        self.last_frame_ok = False

    @staticmethod
    def _text(img, text, xy, scale=.48, color=(238,238,238), thickness=1):
        cv2.putText(img, str(text), xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)

    @staticmethod
    def _safe_float(x, default=0.):
        try:
            f = float(x)
            return f if math.isfinite(f) else default
        except (ValueError, TypeError):
            return default

    def update(self, frame=None, nearby_blocks=None, raw_observation=None,
               action="NONE", reward=0.0, episode=None, action_probabilities=None):
        # NOTE: no fabricated policy probabilities. Only display when explicitly provided.
        self.action_probabilities = action_probabilities
        if frame is not None and isinstance(frame, np.ndarray) and frame.ndim == 3:
            resized = cv2.resize(frame, (self.w, self.h), interpolation=cv2.INTER_LINEAR)
            self.frame = cv2.cvtColor(resized, cv2.COLOR_RGB2BGR)
            self.last_frame_ok = True
        else:
            self.last_frame_ok = False
        if isinstance(raw_observation, dict):
            self.raw = raw_observation
        if episode is not None and self.last_episode is not None and episode != self.last_episode:
            self.total_reward = 0.0
            self.history.clear()
        if episode is not None:
            self.last_episode = episode
        self.reward = self._safe_float(reward)
        self.total_reward += self.reward
        self.history.append(self.reward)
        self.step += 1
        self.action = str(action)
        try:
            self.affordance.build_map(nearby_blocks or {}, frame)
        except Exception as e:
            print("[HUD] Affordance update failed:", repr(e))

    def _bar(self, canvas, x, y, width, label, value, maximum, color):
        self._text(canvas, f"{label}: {value:.0f}/{maximum:.0f}", (x,y-6), .45)
        cv2.rectangle(canvas, (x,y), (x+width,y+12), (57,57,57), -1)
        fill = int(np.clip(value/maximum,0,1)*width)
        cv2.rectangle(canvas, (x,y), (x+fill,y+12), color, -1)
        cv2.rectangle(canvas, (x,y), (x+width,y+12), (140,140,140), 1)

    def _first_person(self):
        if self.frame is None or not self.last_frame_ok:
            img = np.full((self.h,self.w,3), (38,34,30), dtype=np.uint8)
            self._text(img, "FRAME UNAVAILABLE - check screenshot pipeline", (50,self.h//2), .7, (70,170,255), 2)
        else:
            img = self.frame.copy()
        # HUD unobtrusive borders; not a claim to know pixel-accurate object location.
        cx, cy = self.w//2, self.h//2
        for x1,y1,x2,y2 in [(cx-15,cy,cx-5,cy),(cx+5,cy,cx+15,cy),(cx,cy-15,cx,cy-5),(cx,cy+5,cx,cy+15)]:
            cv2.line(img,(x1,y1),(x2,y2),(0,0,0),3)
            cv2.line(img,(x1,y1),(x2,y2),(255,255,255),1)
        cv2.circle(img, (cx,cy), 2, (255,255,255), -1)
        overlay = img.copy()
        cv2.rectangle(overlay,(0,0),(self.w,81),(18,18,18),-1)
        cv2.rectangle(overlay,(0,self.h-84),(self.w,self.h),(18,18,18),-1)
        img = cv2.addWeighted(overlay,.65,img,.35,0)
        self._text(img,"AGENT FIRST-PERSON VIEW",(16,25),.66,(235,220,100),2)
        self._text(img,f"Step {self.step} | Action: {self.action[:70]}",(16,48),.52)
        self._text(img,f"Reward {self.reward:+.3f}    Episode observed sum {self.total_reward:+.2f}",(16,69),.46)
        hp = self._safe_float(self.raw.get('health', 0))
        food = self._safe_float(self.raw.get('food', 0))
        self._bar(img,16,self.h-49,180,'HEALTH',hp,20,(77,75,235))
        self._bar(img,214,self.h-49,180,'FOOD',food,20,(60,180,240))
        p = self.raw.get('position') or {}
        if not isinstance(p,dict): p={}
        self._text(img,f"XYZ {self._safe_float(p.get('x')):.1f} / {self._safe_float(p.get('y')):.1f} / {self._safe_float(p.get('z')):.1f}",(410,self.h-34),.46)
        yaw = self._safe_float(self.raw.get('yaw'))
        self._text(img,f"Yaw {math.degrees(yaw):+.0f} deg | Ground: {bool(self.raw.get('onGround',False))}",(410,self.h-15),.4)
        self._text(img,"RGB camera / not object detection",(16,self.h-11),.36,(170,170,170))
        return img

    def _plot(self, panel, x, y, w, h):
        cv2.rectangle(panel,(x,y),(x+w,y+h),(46,46,46),-1)
        cv2.rectangle(panel,(x,y),(x+w,y+h),(90,90,90),1)
        vals = np.array(self.history,dtype=np.float32)
        if vals.size == 0: return
        lo,hi = min(float(vals.min()),-.1),max(float(vals.max()),.1)
        if hi-lo < .05: hi=lo+.05
        pts = []
        for i,v in enumerate(vals):
            xx=x+int(i/max(len(vals)-1,1)*(w-1))
            yy=y+h-1-int((float(v)-lo)/(hi-lo)*(h-2))
            pts.append((xx,yy))
        if len(pts)>1: cv2.polylines(panel,[np.array(pts,dtype=np.int32)],False,(96,228,162),2,cv2.LINE_AA)
        self._text(panel,f"max {hi:.2f}",(x+5,y+14),.38,(190,190,190))
        self._text(panel,f"min {lo:.2f}",(x+5,y+h-7),.38,(190,190,190))

    def _sidebar(self):
        panel = np.full((self.h,self.side,3),(27,30,37),dtype=np.uint8)
        self._text(panel,"RL DIAGNOSTICS",(15,27),.67,(235,220,100),2)
        best = self.affordance.get_best_target()
        self._text(panel,"HEURISTIC TARGETS (not detections)",(15,51),.43,(195,195,195))
        targets = sorted(self.affordance.targets,key=lambda t:self._safe_float(t.get('score')),reverse=True)[:5]
        y = 75
        if not targets:
            self._text(panel,"No nearby target data",(16,y),.46)
        for i,t in enumerate(targets):
            name=str(t.get('target','?'))[:15]
            direction=str(t.get('direction','?'))[:7]
            score=self._safe_float(t.get('score'))
            self._text(panel,f"{i+1}. {name:<15} {direction:<7} {score:.2f}",(16,y),.43)
            y+=23
        self._text(panel,"REWARD PER STEP",(15,210),.52,(235,220,100))
        self._plot(panel,15,225,self.side-30,99)
        inv=self.raw.get('inventory') or {}
        if not isinstance(inv,dict):inv={}
        items=[f"{k}:{v}" for k,v in inv.items() if self._safe_float(v)>0]
        self._text(panel,"INVENTORY",(15,352),.52,(235,220,100))
        self._text(panel,'  '.join(items[:3])[:42] or '(empty)',(15,373),.42)
        self._text(panel,'  '.join(items[3:6])[:42],(15,392),.42)
        self._text(panel,"Policy probabilities: not supplied",(15,427),.4,(166,166,166))
        return panel

    def render(self):
        cv2.imshow(self.window_name, np.hstack([self._first_person(), self._sidebar()]))
        return (cv2.waitKey(1) & 0xFF) != ord('q')

    def close(self):
        cv2.destroyAllWindows()

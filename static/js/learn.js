/**
 * GestureGlow — Learn module JS
 * Loaded only by templates/learn.html
 */

const API = {
    PROGRESS : "/api/learn/progress",
    STATS    : "/api/learn/stats",
    RECOGNIZE: "/api/recognize",
};

/* ── Sign data ──────────────────────────────────────────────────────────── */
const SIGNS = {
    A:{e:"✊",d:"Fist with thumb resting on side",           x:"All fingers curled, thumb beside index"},
    B:{e:"🖐",d:"Four fingers straight up, thumb folded",    x:"Fingers together pointing up"},
    C:{e:"🤏",d:"Hand curved to form a C shape",             x:"Fingers curved as if holding a round object"},
    D:{e:"☝",d:"Index up, thumb and middle touch at tips",   x:"Middle and thumb form an O, index points up"},
    E:{e:"🤚",d:"All fingers bent low at knuckles",          x:"Fingers bent mid-way, thumb tucked under"},
    F:{e:"👌",d:"Index and thumb pinch, three fingers extend",x:"OK sign with three fingers fanned out"},
    G:{e:"👉",d:"Index and thumb point sideways",            x:"Like a gun shape pointing to the side"},
    H:{e:"✌",d:"Index and middle extended sideways together",x:"Two fingers horizontal, side by side"},
    I:{e:"🤙",d:"Only the pinky extended upward",            x:"Pinky up, all others curled"},
    J:{e:"🤙",d:"Pinky up, trace a J shape in the air",      x:"Like I but draw a J motion"},
    K:{e:"✌",d:"Index and middle up with thumb between",    x:"V shape with thumb raised between fingers"},
    L:{e:"👆",d:"Index up, thumb out — forms an L",          x:"Classic L-shape"},
    M:{e:"✊",d:"Fist with thumb tucked under three fingers", x:"Thumb beneath index, middle, and ring"},
    N:{e:"✊",d:"Fist with thumb tucked under two fingers",   x:"Thumb beneath index and middle only"},
    O:{e:"👌",d:"All fingertips meet thumb tip in a circle",  x:"Round O shape"},
    P:{e:"✌",d:"Like K but rotated to point downward",       x:"K shape aimed toward the floor"},
    Q:{e:"👇",d:"Index and thumb point straight down",       x:"G shape rotated down"},
    R:{e:"🤞",d:"Index and middle fingers crossed",          x:"Two fingers twisted and crossed"},
    S:{e:"✊",d:"Fist with thumb over the curled fingers",   x:"Thumb rests across top of fist"},
    T:{e:"✊",d:"Thumb pushes between index and middle",     x:"Fist with thumb between two fingers"},
    U:{e:"✌",d:"Index and middle together pointing up",     x:"Two fingers side by side, not spread"},
    V:{e:"✌",d:"Index and middle spread apart — peace sign",x:"Classic V / peace sign"},
    W:{e:"🖖",d:"Index, middle, and ring spread wide",       x:"Three fingers spread to form a W"},
    X:{e:"☝",d:"Index finger hooked into a hook",           x:"Index curled forward"},
    Y:{e:"🤙",d:"Thumb and pinky extended out",              x:"Hang-loose / shaka shape"},
    Z:{e:"☝",d:"Index extended, trace a Z in the air",      x:"Draw a Z with the pointing index"},
};
const LETTERS = Object.keys(SIGNS);
const CATS = {
    "All letters": LETTERS,
    "A – G": LETTERS.slice(0, 7),
    "H – N": LETTERS.slice(7, 14),
    "O – Z": LETTERS.slice(14),
};

const BADGES_DEF = [
    {id:"first5",    icon:"★", bg:"#ede8ff", col:"#3C3489", name:"First steps",    desc:"Answer 5 questions",       check:s=>s.quizTotal>=5},
    {id:"streak5",   icon:"◆", bg:"#e5fbf7", col:"#085041", name:"On a roll",      desc:"5 correct in a row",       check:s=>s.streak>=5},
    {id:"abc",       icon:"▲", bg:"#fff8ea", col:"#633806", name:"Alphabet ace",   desc:"Know all 26 letters",      check:s=>s.knownSet.size>=26},
    {id:"xp100",     icon:"●", bg:"#e5f0ff", col:"#0C447C", name:"Century",        desc:"Earn 100 XP",              check:s=>s.xp>=100},
    {id:"xp500",     icon:"◉", bg:"#fff0ee", col:"#993C1D", name:"XP master",      desc:"Earn 500 XP",              check:s=>s.xp>=500},
    {id:"perfect10", icon:"■", bg:"#fdf0f5", col:"#72243E", name:"Perfect round",  desc:"10 correct, no misses",    check:s=>s.quizCorrect>=10&&s.quizTotal===s.quizCorrect},
    {id:"scholar",   icon:"◈", bg:"#f4f1ff", col:"#7c5cbf", name:"Scholar",        desc:"50 XP and 15 mastered",    check:s=>s.xp>=50&&s.knownSet.size>=15},
    {id:"cam10",     icon:"⬟", bg:"#e5fbf7", col:"#0F6E56", name:"Camera hero",    desc:"10 camera challenges done",check:s=>s.camCorrect>=10},
];

/* ── State ──────────────────────────────────────────────────────────────── */
let S = {
    xp:0, streak:0, bestStreak:0,
    quizCorrect:0, quizTotal:0, fcReviewed:0, camCorrect:0,
    knownSet: new Set(),
    mastery:  Object.fromEntries(LETTERS.map(l=>[l,0])),
    badges:   new Set(),
    fcCat:"All letters", fcDeck:[], fcIdx:0,
    qType:"l2d", answered:false, sessionStreak:0,
    challengeLetter:"A",
    startTime: Date.now(),
};

/* ── Persistence ────────────────────────────────────────────────────────── */
async function loadSaved() {
    try {
        const r = await fetch(API.PROGRESS);
        const d = await r.json();
        if (d.stats?.xp !== undefined) {
            S.xp          = d.stats.xp || 0;
            S.streak      = d.stats.streak || 0;
            S.bestStreak  = d.stats.best_streak || 0;
            S.quizCorrect = d.stats.quiz_correct || 0;
            S.quizTotal   = d.stats.quiz_total || 0;
            S.fcReviewed  = d.stats.fc_reviewed || 0;
            (d.stats.badges || []).forEach(b => S.badges.add(b));
        }
        if (d.progress) {
            Object.entries(d.progress).forEach(([l, p]) => {
                S.mastery[l] = p.mastery || 0;
                if ((p.mastery||0) >= 75) S.knownSet.add(l);
            });
        }
        refreshHUD(); addXP(0);
    } catch(e) { console.warn("Could not load saved progress", e); }
}

async function persistLetter(letter, correctDelta) {
    try {
        await fetch(API.PROGRESS, {
            method:"POST", headers:{"Content-Type":"application/json"},
            body: JSON.stringify({letter, mastery:S.mastery[letter], correct_delta:correctDelta}),
        });
    } catch {}
}

function persistStats() {
    const mins = Math.floor((Date.now()-S.startTime)/60000);
    fetch(API.STATS, {
        method:"POST", headers:{"Content-Type":"application/json"},
        body: JSON.stringify({
            xp:S.xp, streak:S.streak, badges:[...S.badges],
            quiz_correct:S.quizCorrect, quiz_total:S.quizTotal,
            fc_reviewed:S.fcReviewed, study_mins:mins,
        }),
    }).catch(()=>{});
}

/* ── XP / HUD ───────────────────────────────────────────────────────────── */
function addXP(n) {
    S.xp += n;
    const pct = S.xp % 100;
    document.getElementById("xpFill").style.width = pct + "%";
    document.getElementById("xpLevelLbl").textContent = "Level " + (Math.floor(S.xp/100)+1);
    document.getElementById("xpNextLbl").textContent  = pct + " / 100 XP";
    checkBadges(); refreshHUD();
}

function refreshHUD() {
    document.getElementById("hudXP").textContent     = S.xp;
    document.getElementById("hudStreak").textContent = S.streak;
    document.getElementById("hudKnown").textContent  = S.knownSet.size;
    const acc = S.quizTotal > 0
        ? Math.round(S.quizCorrect/S.quizTotal*100) + "%" : "—";
    document.getElementById("hudAcc").textContent = acc;
}

/* ── Tabs ───────────────────────────────────────────────────────────────── */
function switchTab(name, btn) {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("panel-" + name).classList.add("active");
    if (name === "progress") renderProgress();
    if (name === "badges")   renderBadges();
}

/* ── Flashcards ─────────────────────────────────────────────────────────── */
function buildDeck() {
    const ls = [...CATS[S.fcCat]];
    for (let i=ls.length-1;i>0;i--){
        const j=Math.floor(Math.random()*(i+1));[ls[i],ls[j]]=[ls[j],ls[i]];
    }
    S.fcDeck=ls; S.fcIdx=0; showCard();
}

function showCard() {
    const l = S.fcDeck[S.fcIdx];
    document.getElementById("fcLetter").textContent = l;
    document.getElementById("fcEmoji").textContent  = SIGNS[l].e;
    document.getElementById("fcDesc").textContent   = SIGNS[l].d;
    document.getElementById("fcDetail").textContent = SIGNS[l].x;
    document.getElementById("fcProg").textContent   = "Card "+(S.fcIdx+1)+" of "+S.fcDeck.length;
    document.getElementById("fcCard").classList.remove("flipped");
}

function flipCard() {
    document.getElementById("fcCard").classList.toggle("flipped");
}

function fcAnswer(known) {
    const l = S.fcDeck[S.fcIdx];
    S.fcReviewed++;
    if (known) {
        S.knownSet.add(l);
        S.mastery[l] = Math.min(100, S.mastery[l]+25);
        S.streak++; if (S.streak>S.bestStreak) S.bestStreak=S.streak;
        addXP(5); persistLetter(l,1); toast("Nice! +5 XP","success");
    } else {
        S.mastery[l] = Math.max(0, S.mastery[l]-10);
        S.streak=0; persistLetter(l,0);
    }
    S.fcIdx = (S.fcIdx+1) % S.fcDeck.length;
    showCard(); persistStats();
}

function initCats() {
    const wrap = document.getElementById("fcCats");
    Object.keys(CATS).forEach(name=>{
        const btn = document.createElement("button");
        btn.className = "cat-pill"+(name==="All letters"?" active":"");
        btn.textContent = name;
        btn.onclick = ()=>{
            document.querySelectorAll(".cat-pill").forEach(p=>p.classList.remove("active"));
            btn.classList.add("active");
            S.fcCat=name; buildDeck();
        };
        wrap.appendChild(btn);
    });
}

/* ── Quiz ───────────────────────────────────────────────────────────────── */
function setQType(t, btn) {
    document.querySelectorAll(".q-type-btn").forEach(b=>b.classList.remove("active"));
    btn.classList.add("active");
    S.qType=t; nextQuestion();
}

function pickType() {
    return S.qType==="mixed"?(Math.random()<.5?"l2d":"d2l"):S.qType;
}

function nextQuestion() {
    S.answered=false;
    document.getElementById("quizFb").textContent="";
    document.getElementById("quizFb").className="quiz-fb";
    document.getElementById("nextQBtn").style.display="none";

    const qtype   = pickType();
    const correct = LETTERS[Math.floor(Math.random()*LETTERS.length)];
    S.currentAnswer = correct;

    const wrongs = LETTERS.filter(l=>l!==correct);
    for(let i=wrongs.length-1;i>0;i--){
        const j=Math.floor(Math.random()*(i+1));[wrongs[i],wrongs[j]]=[wrongs[j],wrongs[i]];
    }
    const opts=[correct,...wrongs.slice(0,3)];
    for(let i=opts.length-1;i>0;i--){
        const j=Math.floor(Math.random()*(i+1));[opts[i],opts[j]]=[opts[j],opts[i]];
    }

    if (qtype==="l2d") {
        document.getElementById("quizQ").textContent = `Which description matches the letter "${correct}"?`;
        document.getElementById("optsGrid").innerHTML = opts.map(l=>
            `<button class="opt-btn" onclick="answerQ(this,'${l}','${qtype}')">${SIGNS[l].d}</button>`
        ).join("");
    } else {
        document.getElementById("quizQ").textContent = `Which letter uses this handshape? "${SIGNS[correct].d}"`;
        document.getElementById("optsGrid").innerHTML = opts.map(l=>
            `<button class="opt-btn" onclick="answerQ(this,'${l}','${qtype}')">${l}</button>`
        ).join("");
    }
}

function answerQ(btn, chosen, qtype) {
    if (S.answered) return;
    S.answered=true; S.quizTotal++;
    const correct  = S.currentAnswer;
    const isRight  = chosen===correct;

    document.querySelectorAll(".opt-btn").forEach(b=>{b.disabled=true;});
    const fb = document.getElementById("quizFb");

    if (isRight) {
        btn.classList.add("correct");
        S.quizCorrect++; S.streak++; S.sessionStreak++;
        if (S.streak>S.bestStreak) S.bestStreak=S.streak;
        S.mastery[correct]=Math.min(100,S.mastery[correct]+15);
        S.knownSet.add(correct);
        const bonus=10+Math.min(S.streak,5);
        addXP(bonus);
        fb.textContent=`Correct! +${bonus} XP`+(S.streak>1?`  (streak ×${S.streak})`:"");
        fb.className="quiz-fb correct";
        persistLetter(correct,1);
    } else {
        btn.classList.add("wrong");
        S.streak=0; S.sessionStreak=0;
        S.mastery[correct]=Math.max(0,S.mastery[correct]-5);
        document.querySelectorAll(".opt-btn").forEach(b=>{
            if(qtype==="l2d"&&b.textContent===SIGNS[correct].d) b.classList.add("reveal");
            if(qtype==="d2l"&&b.textContent===correct) b.classList.add("reveal");
        });
        fb.textContent="Not quite — correct answer highlighted in purple.";
        fb.className="quiz-fb wrong";
        persistLetter(correct,0);
    }

    document.getElementById("streakFill").style.width=Math.min(S.sessionStreak*10,100)+"%";
    document.getElementById("nextQBtn").style.display="block";
    refreshHUD(); checkBadges(); persistStats();
}

/* ── Camera challenge ───────────────────────────────────────────────────── */
let challengeStream=null, challengeAnimId=null, challengeProcessing=false, challengeLastDetect=0;

function newChallengeLetter(scored=false) {
    if (scored) {
        S.camCorrect++;
        S.mastery[S.challengeLetter]=Math.min(100,S.mastery[S.challengeLetter]+20);
        S.knownSet.add(S.challengeLetter);
        S.streak++; if(S.streak>S.bestStreak) S.bestStreak=S.streak;
        addXP(15); persistLetter(S.challengeLetter,1); persistStats();
        toast("Great signing! +15 XP","success");
    }
    const candidates=LETTERS.filter(l=>l!==S.challengeLetter);
    S.challengeLetter=candidates[Math.floor(Math.random()*candidates.length)];
    document.getElementById("challengeLetter").textContent=S.challengeLetter;
    document.getElementById("challengeDesc").textContent=SIGNS[S.challengeLetter].d;
    document.getElementById("resultChip").style.display="none";
    challengeLastDetect=0;
}

async function toggleChallengeCamera() {
    const btn=document.getElementById("camToggleBtn");
    if (challengeStream) {
        challengeStream.getTracks().forEach(t=>t.stop()); challengeStream=null;
        if(challengeAnimId) cancelAnimationFrame(challengeAnimId);
        document.getElementById("learnVideo").style.display="none";
        document.getElementById("camNoFeed").style.display="flex";
        btn.textContent="Start Camera"; return;
    }
    try {
        challengeStream=await navigator.mediaDevices.getUserMedia({video:{width:640,height:480}});
        const vid=document.getElementById("learnVideo");
        vid.srcObject=challengeStream; vid.style.display="block";
        document.getElementById("camNoFeed").style.display="none";
        btn.textContent="Stop Camera";
        await new Promise(res=>{vid.onloadedmetadata=res;});
        runChallengeLoop();
    } catch { toast("Camera access denied","error"); }
}

function runChallengeLoop() {
    const vid=document.getElementById("learnVideo");
    const canvas=document.getElementById("learnCanvas");
    const ctx=canvas.getContext("2d");
    const draw=async()=>{
        if(!challengeStream) return;
        canvas.width=vid.videoWidth; canvas.height=vid.videoHeight;
        ctx.drawImage(vid,0,0);
        const now=Date.now();
        if(now-challengeLastDetect>1500&&!challengeProcessing){
            challengeProcessing=true;
            try {
                const imgData=canvas.toDataURL("image/jpeg",0.7);
                const r=await fetch(API.RECOGNIZE,{
                    method:"POST",headers:{"Content-Type":"application/json"},
                    body:JSON.stringify({image:imgData}),signal:AbortSignal.timeout(4000),
                });
                const d=await r.json();
                if(d.success&&d.gesture===S.challengeLetter&&d.confidence>=0.72){
                    showChallengeResult(true); newChallengeLetter(true);
                } else if(d.success&&d.gesture&&d.gesture!==S.challengeLetter){
                    showChallengeResult(false,d.gesture);
                }
                challengeLastDetect=now;
            } catch{}
            challengeProcessing=false;
        }
        challengeAnimId=requestAnimationFrame(draw);
    };
    draw();
}

function showChallengeResult(correct,detected="") {
    const chip=document.getElementById("resultChip");
    const text=document.getElementById("resultText");
    chip.style.display="flex";
    text.className=correct?"result-correct":"result-wrong";
    text.textContent=correct?"Correct!":"Detected: "+detected;
    setTimeout(()=>{chip.style.display="none";},2000);
}

/* ── Progress ───────────────────────────────────────────────────────────── */
function renderProgress() {
    const mins=Math.floor((Date.now()-S.startTime)/60000);
    document.getElementById("statCorrect").textContent=S.quizCorrect;
    document.getElementById("statTotal").textContent=S.quizTotal;
    document.getElementById("statKnown").textContent=S.knownSet.size;
    document.getElementById("statFC").textContent=S.fcReviewed;
    document.getElementById("statBest").textContent=S.bestStreak;
    document.getElementById("statTime").textContent=mins+"m";
    document.getElementById("progList").innerHTML=LETTERS.map(l=>{
        const pct=S.mastery[l]||0;
        return `<div class="prog-letter-row">
          <div class="prog-l">${l}</div>
          <div class="prog-track"><div class="prog-fill" style="width:${pct}%"></div></div>
          <div class="prog-pct">${pct}%</div>
        </div>`;
    }).join("");
}

/* ── Badges ─────────────────────────────────────────────────────────────── */
function checkBadges() {
    BADGES_DEF.forEach(b=>{
        if(!S.badges.has(b.id)&&b.check(S)){
            S.badges.add(b.id); toast("Badge unlocked: "+b.name+"!","info");
        }
    });
}

function renderBadges() {
    document.getElementById("badgesGrid").innerHTML=BADGES_DEF.map(b=>{
        const u=S.badges.has(b.id);
        return `<div class="badge-card${u?"":" locked"}">
          <div class="badge-icon-wrap" style="background:${b.bg};color:${b.col}">${b.icon}</div>
          <div class="badge-name">${b.name}</div>
          <div class="badge-desc">${b.desc}</div>
          ${u?'<div class="badge-unlocked-label">✓ Unlocked</div>':""}
        </div>`;
    }).join("");
}

/* ── Toast ──────────────────────────────────────────────────────────────── */
let toastTimer;
function toast(msg,type="info") {
    const el=document.getElementById("lToast");
    el.textContent=msg; el.className="toast "+type+" show";
    clearTimeout(toastTimer);
    toastTimer=setTimeout(()=>el.classList.remove("show"),3000);
}

/* ── Boot ───────────────────────────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", ()=>{
    initCats(); buildDeck(); nextQuestion();
    newChallengeLetter(); renderBadges(); refreshHUD();
    loadSaved();
    setInterval(persistStats, 60000);
    window.addEventListener("beforeunload",()=>{
        persistStats();
        if(challengeStream) challengeStream.getTracks().forEach(t=>t.stop());
    });
});
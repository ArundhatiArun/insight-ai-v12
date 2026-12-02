let DATA=null, charts={};

const $=id=>document.getElementById(id);
const esc=v=>String(v??"").replace(/[&<>"']/g,m=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#039;"}[m]));
const fmt=v=>v==null?"—":Number(v).toFixed(3);

const pageMeta={
 overview:["Dataset Overview","A visual summary of your dataset before deeper mathematical analysis."],
 quality:["Data Quality","See missing values, duplicates and cleaning changes."],
 categorical:["Categorical Analysis","Summarize category relationships separately; one-hot encode accepted columns for feature selection and prediction."],
 math:["Mathematics Lab","Use IQR, numeric-only Pearson, and LASSO/L1 selection on numerical + one-hot features."],
 prediction:["Prediction Studio","Train a mixed-data model and predict numerical or categorical outcomes."],
 justification:["Model Justification","Why this domain, target, feature selection and Gradient Boosting prediction were selected."]
};

document.querySelectorAll(".nav-item").forEach(btn=>{
 btn.onclick=()=>{
   document.querySelectorAll(".nav-item").forEach(x=>x.classList.remove("active"));
   document.querySelectorAll(".page").forEach(x=>x.classList.remove("active"));
   btn.classList.add("active");
   const p=btn.dataset.page;
   $("page-"+p).classList.add("active");
   $("pageTitle").textContent=pageMeta[p][0];
   $("pageSub").textContent=pageMeta[p][1];
 };
});

document.querySelectorAll(".math-btn").forEach(btn=>{
 btn.onclick=()=>{
  document.querySelectorAll(".math-btn").forEach(x=>x.classList.remove("active"));
  document.querySelectorAll(".method-panel").forEach(x=>x.classList.remove("active"));
  btn.classList.add("active"); $("math-"+btn.dataset.method).classList.add("active");
 };
});

async function health(){
 try{let r=await fetch("/api/health");let d=await r.json();$("backend").innerHTML='<i style="background:#34d399"></i> Backend ready';}
 catch(e){$("backend").innerHTML='<i style="background:#ef4444"></i> Backend unavailable';}
}
health();

$("file").onchange=()=>{let f=$("file").files[0];$("fileName").textContent=f?f.name:"No file selected";};

$("analyze").onclick=async()=>{
 const f=$("file").files[0];
 if(!f){showError("Please choose a CSV file first.");return}
 $("error").style.display="none";
 $("analyze").textContent="Analysing…";$("analyze").disabled=true;
 const fd=new FormData();fd.append("file",f);fd.append("target",$("target").value);fd.append("domain",$("domain").value);
 try{
  const r=await fetch("/api/analyze",{method:"POST",body:fd});const d=await r.json();
  if(!r.ok)throw new Error(d.error||"Analysis failed");
  DATA=d;populateTarget(d);renderAll(d);
 }catch(e){showError(e.message)}
 finally{$("analyze").textContent="Analyse Dataset";$("analyze").disabled=false}
};

function showError(t){$("error").textContent=t;$("error").style.display="block"}

function populateTarget(d){
 const current=d.dataset.target;
 $("target").innerHTML='<option value="">Auto-select</option>'+d.dataset.column_names
 .map(c=>`<option>${esc(c)}</option>`).join("");
 $("predTarget").innerHTML='<option value="">Use selected target</option>'+d.dataset.column_names
 .map(c=>`<option>${esc(c)}</option>`).join("");
 if(current)$("target").value=current;
 if(current)$("predTarget").value=current;
 refreshTargetTask();
}

function destroy(id){if(charts[id]){charts[id].destroy();delete charts[id]}}

function baseOpts(){
 return {responsive:true,maintainAspectRatio:false,plugins:{legend:{labels:{usePointStyle:true,boxWidth:7,font:{size:10}}}},
 scales:{x:{grid:{display:false},ticks:{font:{size:9}}},y:{grid:{color:"#eef1f5"},ticks:{font:{size:9}}}}};
}

function renderAll(d){renderOverview(d);renderQuality(d);renderCategorical(d);renderMath(d);renderJustification(d);renderPredictionSummary(d)}

function renderOverview(d){
 $("overviewContent").classList.remove("hidden");
 $("sRows").textContent=d.dataset.rows.toLocaleString();
 $("sCols").textContent=d.dataset.columns;
 $("sTypes").textContent=`${d.dataset.numeric} numerical · ${d.dataset.categorical} categorical`;
 $("sTarget").textContent=d.dataset.target||"None";
 $("sDomain").textContent=d.domain.selected;
 $("sConfidence").textContent=`${d.domain.confidence}% detection confidence`;
 const profile=[
  ["Dataset",d.file_name],["Observations",d.dataset.rows.toLocaleString()],
  ["Variables",d.dataset.columns],["Numerical",d.dataset.numeric],
  ["Categorical",d.dataset.categorical],["Target",d.dataset.target||"None"],
  ["Missing cells",d.quality.before.missing_cells],["Duplicate rows",d.quality.before.duplicate_rows]
 ];
 $("profileGrid").innerHTML=profile.map(x=>`<div class="profile-item"><b>${esc(x[1])}</b><span>${esc(x[0])}</span></div>`).join("");

 destroy("composition");charts.composition=new Chart($("compositionChart"),{
 type:"doughnut",data:{labels:["Numerical","Categorical"],datasets:[{data:[d.dataset.numeric,d.dataset.categorical],backgroundColor:["#315efb","#d8def0"],borderWidth:0}]},
 options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{position:"bottom",labels:{usePointStyle:true,font:{size:10}}}}}
 });
 destroy("distribution");
 const vals=d.distribution||[];
 charts.distribution=new Chart($("distributionChart"),{
 type:"bar",data:{labels:vals.map((_,i)=>i+1),datasets:[{label:d.dataset.target||"Target",data:vals,backgroundColor:"#8aa0ff",borderRadius:3,barPercentage:.75}]},
 options:{...baseOpts(),plugins:{legend:{display:false}},scales:{x:{display:false},y:{grid:{color:"#eef1f5"}}}}
 });
 $("targetCaption").textContent=d.dataset.target?`Distribution of ${d.dataset.target}`:"No numerical target";
}

function renderQuality(d){
 $("qualityContent").classList.remove("hidden");$("qualityEmpty").classList.add("hidden");
 const b=d.quality.before,a=d.quality.after;
 $("qMissing").textContent=b.missing_cells;$("qDup").textContent=b.duplicate_rows;
 $("qRows").textContent=a.rows;$("qFilled").textContent=d.quality.missing_filled;
 $("qMissingText").textContent=`${b.missing_percent}% of all cells before cleaning`;
 $("qDupText").textContent=`${b.duplicate_rows} repeated records before cleaning`;
 $("missingMeter").style.width=Math.min(100,b.missing_percent)+"%";
 $("dupMeter").style.width=Math.min(100,b.duplicate_rows/Math.max(1,b.rows)*100)+"%";
 const labels=["Rows","Missing cells","Duplicate rows"];
 destroy("quality");
 charts.quality=new Chart($("qualityChart"),{
 type:"bar",data:{labels,datasets:[
 {label:"Before cleaning",data:[b.rows,b.missing_cells,b.duplicate_rows],backgroundColor:"#a9b9e8",borderRadius:5},
 {label:"After cleaning",data:[a.rows,a.missing_cells,a.duplicate_rows],backgroundColor:"#315efb",borderRadius:5}]},
 options:{...baseOpts(),plugins:{legend:{position:"bottom"}},scales:{x:{grid:{display:false}},y:{beginAtZero:true}}}
 });
 const md=b.missing_detail||[];
 destroy("missing");
 charts.missing=new Chart($("missingChart"),{
 type:"bar",data:{labels:md.map(x=>x.column),datasets:[{label:"Missing before cleaning",data:md.map(x=>x.count),backgroundColor:"#7c3aed",borderRadius:5}]},
 options:{...baseOpts(),indexAxis:"y",plugins:{legend:{display:false}},scales:{x:{beginAtZero:true},y:{grid:{display:false}}}}
 });
 const checks=[
  ["Missing values checked",b.missing_cells===0?"No missing cells":"Missing cells identified"],
  ["Duplicate rows checked",b.duplicate_rows===0?"No duplicates":"Duplicates identified"],
  ["Constant columns checked",`${(b.constant_columns||[]).length} constant columns`],
  ["Numerical variables identified",`${b.numeric_columns} numerical columns`],
  ["Categorical variables identified",`${b.categorical_columns} categorical columns`],
  ["Cleaning completed",`Removed ${d.quality.rows_removed} duplicate rows`]
 ];
 $("checklist").innerHTML=checks.map(x=>`<div class="check"><b>✓</b><span><strong>${esc(x[0])}</strong><br><small>${esc(x[1])}</small></span></div>`).join("");
}

function renderCategorical(d){
 $("categoricalContent").classList.remove("hidden");
 $("categoricalEmpty").classList.add("hidden");
 const e=d.encoding||{};
 const sums=e.summaries||[];
 const rels=(d.pearson&&d.pearson.categorical_pairs)||[];
 $("cCatCount").textContent=(e.categorical_columns||[]).length;
 $("cEncodedCount").textContent=e.encoded_count||0;
 $("cRelationCount").textContent=rels.length;
 $("cStatus").textContent=(e.encoded_count||0)>0?"Ready":"Not needed";
 $("cStatusText").textContent=(e.encoded_count||0)>0?"Used by LASSO / prediction":"No encoded categorical features";

 destroy("catCount");
 charts.catCount=new Chart($("categoryCountChart"),{
  type:"bar",
  data:{labels:sums.map(x=>x.column),datasets:[{label:"Categories",data:sums.map(x=>x.categories),
  backgroundColor:sums.map(x=>x.status==="ONE-HOT"?"#5b7cff":"#cfd5df"),borderRadius:5}]},
  options:{...baseOpts(),indexAxis:"y",plugins:{legend:{display:false}},
  scales:{x:{beginAtZero:true,title:{display:true,text:"Number of categories"}},y:{grid:{display:false}}}}
 });

 const first=sums.find(x=>x.top&&x.top.length);
 const freq=first?first.top:[];
 $("categoryFreqCaption").textContent=first?`Top values in ${first.column}`:"No categorical values";
 destroy("catFreq");
 charts.catFreq=new Chart($("categoryFreqChart"),{
  type:"bar",data:{labels:freq.map(x=>x.category),datasets:[{label:"Records",data:freq.map(x=>x.count),
  backgroundColor:"#7c3aed",borderRadius:5}]},
  options:{...baseOpts(),indexAxis:"y",plugins:{legend:{display:false}},
  scales:{x:{beginAtZero:true,title:{display:true,text:"Frequency"}},y:{grid:{display:false}}}}
 });

 $("encodingTable").innerHTML=sums.length?`<table><thead><tr><th>Column</th><th>Categories</th><th>Encoded features</th><th>Status</th></tr></thead><tbody>${
  sums.map(x=>`<tr><td><b>${esc(x.column)}</b></td><td>${x.categories}</td><td>${x.encoded}</td><td>${
   x.status==="ONE-HOT"?'<span class="badge">One-Hot</span>':'<span class="small">Excluded</span>'
  }</td></tr>`).join("")
  }</tbody></table>`:
  '<div class="empty-state">No categorical columns were detected.</div>';

 $("pearsonBridgeNote").textContent=e.pearson_note||"Pearson is calculated on numerical columns only; category associations are separate.";
 $("categoricalPearsonTable").innerHTML=rels.length?`<table><thead><tr><th>Categorical X</th><th>Categorical Y</th><th>Cramer’s V</th><th>Relation</th></tr></thead><tbody>${
  rels.map(x=>`<tr><td>${esc(x.x)}</td><td>${esc(x.y)}</td><td><b>${x.v ?? x.r}</b></td><td>${x.measure ? "Categorical association (Cramer's V)" : interpret(x.r)}</td></tr>`).join("")
  }</tbody></table>`:
  `<div class="empty-state">${"No valid categorical pair association was available. At least two varying categorical columns are needed."}</div>`;

 const skipped=e.skipped||[];
 $("encodingSkipped").innerHTML=skipped.length
  ?skipped.map(x=>`<div class="skip-item"><b>${esc(x.column)}</b><span>${esc(x.reason)}</span></div>`).join("")
  :'<div class="success-note">Each categorical column is handled by a data-based encoding decision; exclusions are shown with their reason.</div>';
}

function renderMath(d){$("mathContent").classList.remove("hidden");$("mathEmpty").classList.add("hidden");renderIQR(d);renderLasso(d);renderPearson(d)}

function renderIQR(d){
 const keys=Object.keys(d.iqr||{});let selected=keys.slice(0,8);
 // Combined before/after boxplot representation using summary stats. Before includes outlier whisker range;
 // after shows non-outlier range, allowing direct visual comparison without page overflow.
 destroy("iqr");
 const labels=[], beforeMin=[],beforeQ1=[],beforeMed=[],beforeQ3=[],beforeMax=[],afterMin=[],afterQ1=[],afterMed=[],afterQ3=[],afterMax=[];
 selected.forEach(k=>{
  const v=d.iqr[k];if(v.q1==null)return;labels.push(k);
  beforeMin.push(v.lower);beforeQ1.push(v.q1);beforeMed.push(v.median);beforeQ3.push(v.q3);beforeMax.push(v.upper);
  afterMin.push(v.after.length?Math.min(...v.after):v.q1);afterQ1.push(v.q1);afterMed.push(v.median);afterQ3.push(v.q3);afterMax.push(v.q3);
 });
 // Use a compact grouped range visualization; each variable shows before/after quartile center lines.
 charts.iqr=new Chart($("iqrChart"),{
 type:"bar",data:{labels,datasets:[
  {label:"Before · Q1",data:beforeQ1,backgroundColor:"#aab8df",borderRadius:4},
  {label:"Before · Median",data:beforeMed,backgroundColor:"#7185c8",borderRadius:4},
  {label:"Before · Q3",data:beforeQ3,backgroundColor:"#4d67b8",borderRadius:4},
  {label:"After · Q1",data:afterQ1,backgroundColor:"#bde7d7",borderRadius:4},
  {label:"After · Median",data:afterMed,backgroundColor:"#54b990",borderRadius:4},
  {label:"After · Q3",data:afterQ3,backgroundColor:"#198a62",borderRadius:4}
 ]},
 options:{...baseOpts(),plugins:{legend:{position:"bottom"}},scales:{x:{grid:{display:false},ticks:{maxRotation:35}},y:{grid:{color:"#eef1f5"}}}}
 });
 $("iqrTable").innerHTML=`<table><thead><tr><th>Variable</th><th>Q1</th><th>Median</th><th>Q3</th><th>IQR</th><th>Fence range</th><th>Outliers</th></tr></thead><tbody>${
 keys.map(k=>{let v=d.iqr[k];return `<tr><td>${esc(k)}</td><td>${fmt(v.q1)}</td><td>${fmt(v.median)}</td><td>${fmt(v.q3)}</td><td>${fmt(v.iqr)}</td><td>${fmt(v.lower)} → ${fmt(v.upper)}</td><td><b>${v.outliers}</b></td></tr>`}).join("")
 }</tbody></table>`;
}

function renderLasso(d){
 const l=d.lasso;destroy("lasso");
 if(!l.used){$("lassoTable").innerHTML=`<div class="empty-state">${esc(l.reason)}</div>`;return}
 const vals=l.features||[];
 const encodedUsed=l.encoded_used||0, numericUsed=l.numeric_used||0;
 const lassoNote=document.getElementById("lassoNote");
 if(lassoNote) lassoNote.textContent=`Input space: ${numericUsed} numerical + ${encodedUsed} encoded categorical features. ${l.reason||""}`;
 charts.lasso=new Chart($("lassoChart"),{
 type:"bar",data:{labels:vals.map(x=>x.feature),datasets:[{label:"Standardised coefficient / feature importance",data:vals.map(x=>x.coef),
 backgroundColor:vals.map(x=>x.selected?"#315efb":"#cdd3df"),borderRadius:4}]},
 options:{...baseOpts(),indexAxis:"y",plugins:{legend:{display:false}},scales:{x:{grid:{color:"#eef1f5"}},y:{grid:{display:false},ticks:{font:{size:9}}}}}
 });
 $("lassoTable").innerHTML=`<table><thead><tr><th>Feature</th><th>Coefficient</th><th>Status</th></tr></thead><tbody>${
 vals.map(x=>`<tr><td>${esc(x.feature)}</td><td>${x.coef.toFixed(6)}</td><td>${x.selected?'<span class="badge">Retained</span>':'<span class="small">Zeroed</span>'}</td></tr>`).join("")
 }</tbody></table>`;
}

function renderPearson(d){
 const p=d.pearson, cols=p.view_columns||p.columns||[], matrix=p.view_matrix||p.matrix||[], n=cols.length;
 destroy("pearson");
 if(!n){$("pearsonTable").innerHTML='<div class="empty-state">At least two usable numeric variables are required.</div>';return}
 const pts=[];for(let y=0;y<n;y++)for(let x=0;x<n;x++)pts.push({x,y,v:matrix[y][x]??0});
 charts.pearson=new Chart($("pearsonChart"),{
 type:"scatter",data:{datasets:[{label:"Pearson r",data:pts,pointRadius:Math.max(7,Math.min(18,330/n)),pointHoverRadius:18,
 pointBackgroundColor:pts.map(pt=>heatColor(pt.v)),pointBorderWidth:0}]},
 options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:false},tooltip:{callbacks:{label:ctx=>{
 const pt=ctx.raw;return `${cols[pt.y]} × ${cols[pt.x]}: r=${pt.v.toFixed(3)}`;
 }}}},
 scales:{x:{min:-.5,max:n-.5,ticks:{stepSize:1,callback:v=>cols[v]||"",font:{size:9}},grid:{display:false}},
 y:{min:-.5,max:n-.5,reverse:true,ticks:{stepSize:1,callback:v=>cols[v]||"",font:{size:9}},grid:{display:false}}}}
 });
 const rows=p.pairs||[];
 $("pearsonTable").innerHTML=`<table><thead><tr><th>Variable X</th><th>Variable Y</th><th>r</th><th>Interpretation</th></tr></thead><tbody>${
 rows.map(x=>`<tr><td>${esc(x.x)}</td><td>${esc(x.y)}</td><td><b>${x.r}</b></td><td>${interpret(x.r)}</td></tr>`).join("")
 }</tbody></table>`;
}
function heatColor(v){const t=(v+1)/2;return `rgba(${Math.round(49+150*(1-t))},${Math.round(94+90*t)},${Math.round(251*t+45)},.88)`}
function interpret(r){let a=Math.abs(r);return a>=.8?"Very strong":a>=.6?"Strong":a>=.4?"Moderate":a>=.2?"Weak":"Very weak"}


let PREDICTION=null;
function renderPredictionSummary(d){
 $("predictionEmpty").classList.remove("hidden");
 $("predictionResults").classList.add("hidden");
 if(d.prediction && d.prediction.available){
   $("predictionStatus").textContent=`Ready to train ${d.prediction.task} for target “${d.prediction.target}”. Gradient Boosting is selected automatically; click Train & Evaluate.`;
 }
}
async function refreshTargetTask(){
 const f=$("file").files[0];
 const target=$("predTarget").value || $("target").value || "";
 if(!f || !target){$("predictionStatus").textContent="Choose a target column to detect regression vs classification automatically.";return}
 const fd=new FormData();fd.append("file",f);fd.append("target",target);
 $("predictionStatus").textContent="Detecting target type…";
 try{
  const r=await fetch("/api/target-info",{method:"POST",body:fd});const d=await r.json();
  if(!r.ok)throw new Error(d.error||"Could not inspect target");
  const task=d.task==="regression"?"REGRESSION":d.task==="classification"?"CLASSIFICATION":"UNSUPPORTED";
  const modelSelect=$("predModel");
  const suffix=d.task==="classification"?"Classifier":d.task==="regression"?"Regressor":"Unavailable";
  modelSelect.options[0].textContent=`Gradient Boosting ${suffix} (selected automatically)`;
  modelSelect.value="Gradient Boosting";
  $("predictionStatus").textContent=`Target: ${d.target} · Automatically detected task: ${task}. ${d.reason} Gradient Boosting will use the matching classifier or regressor automatically.`;
  $("predictionStatus").classList.toggle("warning",d.task==="unsupported");
  $("predictionResults").classList.add("hidden");$("predictionEmpty").classList.remove("hidden");PREDICTION=null;
 }catch(e){$("predictionStatus").textContent=e.message;$("predictionStatus").classList.add("warning")}
}
$("predTarget").addEventListener("change",()=>{
 const chosen=$("predTarget").value;
 if(chosen) $("target").value=chosen;
 refreshTargetTask();
});
$("target").addEventListener("change",()=>{
 const chosen=$("target").value;
 $("predTarget").value=chosen;
 refreshTargetTask();
});

$("trainModel").onclick=async()=>{
 const f=$("file").files[0]; if(!f){$("predictionStatus").textContent="Please choose a CSV file on Dataset Overview first.";return}
 const fd=new FormData(); fd.append("file",f);
 fd.append("target",$("predTarget").value || $("target").value || "");
 fd.append("model","Gradient Boosting");
 $("trainModel").disabled=true; $("trainModel").textContent="Training…";
 $("predictionStatus").textContent="Preparing mixed features and evaluating on held-out data…";
 try{
  const r=await fetch("/api/train",{method:"POST",body:fd}); const d=await r.json();
  if(!r.ok || !d.available) throw new Error(d.reason||d.error||"Could not train a model.");
  PREDICTION=d; renderPrediction(d);
 }catch(e){$("predictionStatus").textContent=e.message;$("predictionStatus").classList.add("warning")}
 finally{$("trainModel").disabled=false;$("trainModel").textContent="Train & Evaluate"}
};
function renderPrediction(d){
 $("predictionEmpty").classList.add("hidden"); $("predictionResults").classList.remove("hidden");
 $("predictionStatus").textContent=`Model ready · ${d.rows_used} labelled rows · ${d.numeric_features} numerical + ${d.categorical_features} categorical predictors.`;
 $("predictionStatus").classList.remove("warning");
 $("pTask").textContent=d.task==="regression"?"Regression":"Classification";
 $("pTargetName").textContent=`Target: ${d.target}`;
 $("pModelName").textContent=d.model;
 $("pTrainRows").textContent=d.train_rows; $("pTestRows").textContent=`${d.test_rows} held-out test rows`;
 $("pFeatureCount").textContent=d.features_used;
 $("pFeatureTypes").textContent=`selected encoded features · ${d.original_predictors} source columns`;
 $("predictionMetrics").innerHTML=Object.entries(d.metrics||{}).map(([k,v])=>`<div class="metric-pill"><span>${esc(k.toUpperCase().replace("_"," "))}</span><b>${v==null?"—":esc(v)}</b></div>`).join("");
 $("predictionNotes").innerHTML=(d.notes||[]).map(n=>`<div class="feature">${esc(n)}</div>`).join("");
 $("predictionExcluded").innerHTML=Object.entries(d.excluded||{}).map(([k,v])=>`<div class="feature"><b>${esc(k)}</b> — ${esc(v)}</div>`).join("")||'<div class="feature">No columns were excluded by the current checks.</div>';
 $("regressionResults").classList.toggle("hidden",d.task!=="regression");
 $("classificationResults").classList.toggle("hidden",d.task!=="classification");
 if(d.task==="regression"){
   destroy("actualPredChart");
   const pts=d.actual_predicted||[];
   charts.actualPredChart=new Chart($("actualPredChart"),{type:"line",data:{labels:pts.map((_,i)=>i+1),datasets:[
    {label:"Actual",data:pts.map(x=>x.actual),borderWidth:2,tension:.15},
    {label:"Predicted",data:pts.map(x=>x.predicted),borderWidth:2,tension:.15}
   ]},options:baseOpts()});
 }else{
   const labels=d.class_labels||[], cm=d.confusion_matrix||[];
   $("confusionTable").innerHTML=`<table><thead><tr><th>Actual \\ Predicted</th>${labels.map(x=>`<th>${esc(x)}</th>`).join("")}</tr></thead><tbody>${labels.map((lab,i)=>`<tr><th>${esc(lab)}</th>${(cm[i]||[]).map(v=>`<td>${v}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
 }
 $("predictionFields").innerHTML=(d.feature_fields||[]).map((f,i)=>{
   const id=`pred-field-${i}`;
   const control=f.type==="select"
    ? `<select id="${id}">${(f.choices||[]).map(v=>`<option ${v===f.default?"selected":""}>${esc(v)}</option>`).join("")}</select>`
    : `<input id="${id}" type="${f.type==="number"?"number":"text"}" step="any" value="${esc(f.default)}" placeholder="${esc(f.name)}">`;
   return `<label class="prediction-field"><span>${esc(f.name)} <small>${esc(f.feature_type)}</small></span>${control}</label>`;
 }).join("");
 $("predictionFields").dataset.fields=JSON.stringify(d.feature_fields||[]);
 $("predictionOutput").classList.add("hidden");
}
$("runPrediction").onclick=async()=>{
 if(!PREDICTION){return}
 const fields=JSON.parse($("predictionFields").dataset.fields||"[]"), values={};
 fields.forEach((f,i)=>values[f.name]=$(`pred-field-${i}`).value);
 $("runPrediction").disabled=true; $("runPrediction").textContent="Predicting…";
 try{
  const r=await fetch("/api/predict",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({model_id:PREDICTION.model_id,values})});
  const d=await r.json(); if(!r.ok)throw new Error(d.error||"Prediction failed");
  $("predictionOutput").classList.remove("hidden");
  $("predictionOutput").innerHTML=`<span>Predicted ${esc(d.target)}</span><strong>${esc(d.display)}</strong><small>${esc(d.model)} · ${d.task}</small>`+
    (d.probabilities?`<div class="prob-list">${d.probabilities.map(p=>`<div><span>${esc(p.class)}</span><b>${(p.probability*100).toFixed(1)}%</b></div>`).join("")}</div>`:"");
 }catch(e){$("predictionOutput").classList.remove("hidden");$("predictionOutput").textContent=e.message}
 finally{$("runPrediction").disabled=false;$("runPrediction").textContent="Predict outcome"}
};


function renderJustification(d){
 $("justificationContent").classList.remove("hidden");$("justEmpty").classList.add("hidden");
 $("jDomain").textContent=d.domain.selected;$("jDomainText").textContent=d.domain.justification;
 $("domainMeter").style.width=d.domain.confidence+"%";
 $("signals").innerHTML=(d.domain.signals||[]).map(x=>`<span class="chip">${esc(x)}</span>`).join("");
 $("jTarget").textContent=d.dataset.target||"None";
 const l=d.lasso;
 $("selectedCount").textContent=l.selected.length;$("removedCount").textContent=l.removed.length;$("excludedCount").textContent=d.excluded_features.length;
 $("selectedFeatures").innerHTML=(l.selected.length?l.selected:["None"]).map(x=>`<div class="feature">${esc(x)}</div>`).join("");
 $("removedFeatures").innerHTML=(l.removed.length?l.removed:["None"]).map(x=>`<div class="feature">${esc(x)}</div>`).join("");
 $("excludedFeatures").innerHTML=(d.excluded_features.length?d.excluded_features.map(x=>`${x.feature} — ${x.reason}`):["None"]).map(x=>`<div class="feature">${esc(x)}</div>`).join("");
}

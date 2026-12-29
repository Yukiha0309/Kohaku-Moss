'use strict';

// Separate state from the normal training form. Only a deliberate "保存草稿"
// persists prompts in this WebView profile.
const sliderState = {
  materials: {}, groupPanel: false,
  config: null, models: [], history: [], plan: null, result: null, error: '', logDir: '',
  value: 0, advanced: false, guide: false, resources: false, example: 'style',
};
const sliderDraft = 'kohaku.moss.slider.draft.v1';
const sliderModes = {text:'文本引导', pairs:'配对图片', joint:'图文联合'};
const sliderMaxGroups = 63;

// Keep the three material forms isolated. Only model and training settings
// carry over when changing modes. Always copy groups before editing.
function sliderGroup(source) {
  const value=(key,def='')=>typeof source?.[key]==='string'?source[key]:def;
  return {
    negative:value('negative'),positive:value('positive'),
    scenes:value('scenes'),weight:value('weight','1'),
  };
}
function sliderInputs(source) {
  const values={name:'',negativeLabel:'',positiveLabel:'',source:'',fallback:'',
    anchorEnabled:false,anchors:'',anchorWeight:'0.25',textPercent:50};
  for (const key in values) {
    if (typeof source?.[key]===typeof values[key]) values[key]=source[key];
  }
  const groups=Array.isArray(source?.groups)?source.groups.map(sliderGroup):[];
  if (groups.length>sliderMaxGroups) throw new Error('每个滑块最多可添加 63 个附加组。');
  return {...values,...sliderGroup(source),groups};
}
const sliderExamples = {
  style: {
    negativeLabel:'厚涂', positiveLabel:'水彩',
    negative:'oil painting with thick, textured impasto brush strokes',
    positive:'watercolor painting with transparent washes and soft edges',
    scenes:'a ceramic teapot on a wooden table\na small fishing boat on a lake\na red bicycle beside a stone wall\na mountain village in the distance',
  },
  age: {
    negativeLabel:'较年轻的成人', positiveLabel:'较年长的成人',
    negative:'a younger adult around 25 years old, youthful adult facial features',
    positive:'an older adult around 65 years old, mature facial features and fine wrinkles',
    scenes:'a portrait of a woman in a plain shirt, soft daylight\na man looking at the camera in a studio\na woman wearing a blue jacket in a park\na man reading a book by the window, side view',
  },
  material: {
    negativeLabel:'木质', positiveLabel:'金属',
    negative:'made of natural oak with fine wood grain',
    positive:'made of polished stainless steel with metallic reflections',
    scenes:'a simple chair in a studio\na sculpted horse on a pedestal\na spoon on a plain table\na round bowl in side view',
  },
  season: {
    negativeLabel:'冬季', positiveLabel:'夏季',
    negative:'in winter with snow on the ground and bare branches',
    positive:'in summer with lush green foliage and tall grass',
    scenes:'a cottage on a hillside\na winding path by a river\na row of trees beside a park bench\na quiet village square',
  },
  color: {
    negativeLabel:'蓝色', positiveLabel:'红色',
    negative:'painted deep blue', positive:'painted vivid red',
    scenes:'a round disk on a plain light background\na wooden toy car on a table\na metal mailbox beside a road\na simple garden chair on a lawn',
  },
};

function sliderDefaults() {
  const { weights, transformer, output, gpu_index } = form;
  return { weights, transformer, output, gpu_index, mode: 'text', ...sliderInputs(),
    preset: 'balanced', size: '512', seed: '42', steps: '200',
    trajectory: '8', rank: '8', lr: '0.0001' };
}

function sliderReadDraft() {
  const saved=JSON.parse(localStorage.getItem(sliderDraft));
  if (!saved || typeof saved!=='object') throw new Error('没有可读取的滑块草稿。');
  const next=sliderDefaults(), materials={};
  for (const k in next) if (typeof saved[k]===typeof next[k]) next[k]=saved[k];
  if (!Object.hasOwn(sliderModes,next.mode)) next.mode='text';
  for (const mode in sliderModes) {
    if (saved.materials) {
      materials[mode]=sliderInputs(mode===next.mode?saved:saved.materials[mode]);
    } else {
      // v1 drafts kept the text and image inputs together, with per-mode names.
      const old=mode===next.mode?saved:saved.namesByMode?.[mode];
      materials[mode]=sliderInputs({
        name:old?.name, negativeLabel:old?.negativeLabel, positiveLabel:old?.positiveLabel,
        ...(mode==='text'?sliderGroup(saved):mode==='pairs'?{source:saved.source,fallback:saved.fallback}:{}),
      });
    }
  }
  sliderState.materials=materials;
  sliderState.config={...next,...sliderInputs(materials[next.mode])};
  sliderState.groupPanel=sliderState.config.groups.length>0;
}

function sliderRequest() {
  const {weights,transformer,output,gpu_index,...slider}=sliderState.config;
  if (slider.mode==='pairs') {
    for (const k of ['negative','positive','scenes','weight','groups']) delete slider[k];
  } else {
    slider.groups=slider.groups.map(sliderGroup);
    if (slider.mode==='joint') delete slider.scenes;
    else { delete slider.source; delete slider.fallback; }
  }
  if (slider.mode!=='joint') delete slider.textPercent;
  if (!slider.anchorEnabled) { delete slider.anchors; delete slider.anchorWeight; }
  return {form:{weights,transformer,output,gpu_index},slider};
}

function sliderView() {
  sliderState.config ||= sliderDefaults();
  return sliderLayout();
}

let sliderHistoryRevision=0;
async function sliderLoad() {
  const revision=++sliderHistoryRevision;
  const {weights} = sliderState.config;
  try {
    const [list, history] = await Promise.all([
      rpc('models', {path: weights}), rpc('sliderHistory')]);
    if (sliderState.config.weights === weights) sliderState.models = list;
    if (revision===sliderHistoryRevision) sliderState.history = history;
    if (page === 'slider') {
      const select = $('[data-sl="transformer"]');
      if (select) select.innerHTML = sliderModelOptions();
      const area = $('#slHistory');
      if (area) area.innerHTML = sliderHistory();
    }
  } catch(e) {
    toast(e.message);
  }
}

function sliderOption(x, name, selected) {
  return `<option value="${esc(x)}" ${String(x)===String(selected)?'selected':''}>${esc(name)}</option>`;
}
function sliderModelOptions() {
  const current = sliderState.config.transformer;
  const files = [...new Set([current, ...sliderState.models].filter(Boolean))];
  return sliderOption('', '请选择底模', current)+files.map(x=>sliderOption(x,x,current)).join('');
}
function slField(k, label, hint='', ph='', type='input', options=[], group=null) {
  const key=group==null?k:`groups.${group}.${k}`;
  const v=(group==null?sliderState.config:sliderState.config.groups[group])[k];
  const id='sl-'+key.replaceAll('.','-');
  const attrs=`data-sl="${key}" id="${id}" placeholder="${esc(ph)}" autocomplete="off"${hint?` aria-describedby="${id}-hint"`:''}`;
  let field = `<input ${attrs} value="${esc(v)}">`;
  if (type==='weight') field=`<input ${attrs} type="number" min="0.01" max="${k==='anchorWeight'?2:10}" step="any" value="${esc(v)}">`;
  if (type==='textarea') field=`<textarea ${attrs} spellcheck="false">${esc(v)}</textarea>`;
  if (type==='select') field=`<select ${attrs}>${k==='transformer'?sliderModelOptions():options.map(x=>Array.isArray(x)?sliderOption(x[0],x[1],v):sliderOption(x,x,v)).join('')}</select>`;
  if (type==='dir') field=`<div class="row">${field}${ib('slider:pick-'+k,'folder','选择'+label)}</div>`;
  return `<div class="field"><label for="${id}">${esc(label)}</label>${field}${hint?`<small id="${id}-hint">${esc(hint)}</small>`:''}</div>`;
}

function sliderReading() {
  const {value:s,config:c}=sliderState;
  const label=s<0?c.negativeLabel||'负端概念':s>0?c.positiveLabel||'正端概念':'原样';
  const tone=s<0?'slNeg':s>0?'slPos':'';
  return `<div class="slReading ${tone}"><span class="cut">${esc(label)}</span>
    <output id="slVal" for="slRange">${s>0?'+':''}${fmt(s)}</output></div>
    <div class="slSummary">${s===0?'权重为 0 时关闭本滑块，保留底模和已叠加的 LoRA。':'用同一个文件调到这个强度。数值决定方向和幅度，其他 LoRA 仍按原权重生效。'}</div>`;
}

function sliderDial() {
  const {config:c,value}=sliderState;
  return `<section class="box slDial">
   <div class="slAxis">
    <div class="spread"><div class="row"><h2>概念滑块 LoRA</h2><span class="slBadge">权重演示</span></div>
     ${btn('slider:zero','归零','','link')}</div>
    <div class="slRail">
      <input id="slRange" type="range" min="-1" max="1" step="0.01" value="${value}" aria-label="滑块位置">
    </div>
    <div class="slMarks">
      <button type="button" data-a="slider:left" class="slNeg"><b>−1</b><span class="cut" id="slNeg">${esc(c.negativeLabel||'负端概念')}</span></button>
      <button type="button" data-a="slider:zero">0　原样</button>
      <button type="button" data-a="slider:right" class="slPos"><span class="cut" id="slPos">${esc(c.positiveLabel||'正端概念')}</span><b>+1</b></button>
    </div>
    <div class="slHelp">拖动了解正负方向。这里只演示权重，不会改变训练参数或生成图片。</div>
   </div>
   <div class="slReadout">
     <div class="slCaption">普通 LoRA 加载器 · 模型强度</div>
     <div id="slReading" aria-live="polite">${sliderReading()}</div>
   </div>
  </section>`;
}

function sliderTextShare(percent) {
  return `文字 ${percent}%　·　图片 ${100-percent}%`;
}

function sliderShare() {
  const percent=sliderState.config.textPercent, value=esc(sliderTextShare(percent));
  return `<div class="slShare">
    <div class="spread wrap"><label for="sl-textPercent">联合训练占比</label>
      <output id="slShares" for="sl-textPercent">${value}</output></div>
    <input type="range" id="sl-textPercent" data-sl="textPercent" min="1" max="99" step="1" value="${esc(percent)}"
      style="--share:${Number(percent)}%" aria-describedby="sl-share-tip" aria-valuetext="${value}">
    <small id="sl-share-tip">右移提高文字损失的占比，图片补足剩余部分。锚点损失单独计算。</small>
  </div>`;
}

function sliderGroupPanel() {
  const {mode,groups}=sliderState.config, joint=mode==='joint';
  const fieldName=joint?'配对子目录名':'中性场景';
  const placeholder=joint?'001\n002':'a quiet street in the rain\na sailboat in a bay';
  const title=groups.length?`多组描述 · 主组 + ${groups.length} 个附加组`:'多组描述与权重';
  return slDetails('groupPanel',title,`
    <small>${joint?'主组的两端描述必填，默认适用于全部配对。附加组会覆盖指定目录的描述和权重。每行一个子目录名，保留前导零，同一目录只填一次。':'上方是主组。为同一概念补充不同场景和两端说法，每行一个中性场景。保持各组方向一致。'}</small>
    ${groups.length?`<div class="slGroupWeight">
      ${slField('weight','主组权重','','1','weight')}
      <small>各组权重范围为 0.01 至 10。数值越大，该组的损失占比越高。${joint?'如全部目录都已分组，主组不参与。':''}</small>
    </div>`:''}
    ${groups.map((_,i)=>`<div class="slGroup" id="sl-group-${i}">
      <div class="spread"><strong>描述组 ${i+2}</strong>
        ${btn('slider:group-remove-'+i,'移除','','link',`aria-label="移除描述组 ${i+2}"`)}</div>
      <div class="slTwo">
        ${slField('negative','−1 负端描述','','该组希望看到的负端特征','textarea',[],i)}
        ${slField('positive','+1 正端描述','','该组希望看到的正端特征','textarea',[],i)}
      </div>
      <div class="slGroupData">
        ${slField('scenes',fieldName+' · 每行一个','',placeholder,'textarea',[],i)}
        ${slField('weight','组权重','','1','weight',[],i)}
      </div>
    </div>`).join('')}
    <div class="spread wrap">
      ${btn('slider:group-add',groups.length>=sliderMaxGroups?'已达 63 个附加组':'添加描述组','plus','btn',groups.length>=sliderMaxGroups?'disabled':'')}
      ${btn('slider:groups-demo','填入多组示例','','link','title="使用上方所选概念替换主组和附加组，保留图片目录"')}
    </div>`);
}

function sliderAnchors() {
  const c=sliderState.config;
  return `<div class="slAnchor">
    <label class="slToggle" for="sl-anchorEnabled">
      ${icon('shield')}<span class="grow">锚点保护</span>
      <input type="checkbox" role="switch" id="sl-anchorEnabled" data-sl="anchorEnabled"
        aria-describedby="sl-anchor-tip" ${c.anchorEnabled?'checked':''}>
    </label>
    <small id="sl-anchor-tip">让无关场景尽量保持底模的表现。开启会增加每步耗时。</small>
    ${c.anchorEnabled?`<div class="slGap">
      ${slField('anchors','保护场景 · 每行一条','写完整场景，避开正负目标和正在训练的中性场景。','例如练人物年龄时，可填 a stone bridge over a river, empty landscape','textarea')}
      ${slField('anchorWeight','保护权重 · 0.01 至 2','每步随机轮用一条，在 −1 和 +1 两端约束变化。过高可能削弱滑块效果。','0.25','weight')}
    </div>`:''}
  </div>`;
}

function sliderMaterial() {
  const c=sliderState.config,text=c.mode==='text', joint=c.mode==='joint';
  const end=(key,side,sign,example,desc)=>`<div class="slEndpoint ${sign==='−'?'slNeg':'slPos'}">
    <div class="row"><b>${sign}1</b><strong>${side}</strong></div>
    ${slField(key+'Label',side+'名称','',example)}
    ${text||joint?slField(key,side+'描述','',desc,'textarea'):''}
  </div>`;
  return `<section class="slSection">
    <div class="spread wrap"><h2>训练素材</h2><div class="tabs slModes" role="group" aria-label="训练素材类型">
      ${Object.entries(sliderModes).map(([key,title])=>btn('slider:'+key,title,'',key===c.mode?'active':'',`aria-pressed="${key===c.mode}"`)).join('')}
    </div></div>
    <p class="slHint">${text?'一次只练一个属性。名称用来区分方向，描述才参与训练。负端也要写希望看到的特征。':joint?'为配对图补充文字方向。两端短描述会分别追加到每组的共同描述后，图文方向要一致。':'每组放同一主体的两种版本，只改希望控制的特征。名称供识别，训练信号来自图片。'}</p>
    ${text||joint?`<div class="slTemplates">
      <label for="slTemplate">从示例开始</label>
      <select id="slTemplate" aria-label="选择示例">
        ${[['style','画风'],['age','年龄'],['material','材质'],['season','季节'],['color','颜色']].map(x=>sliderOption(...x,sliderState.example)).join('')}
      </select>${btn('slider:demo','填入示例','plus','link')}
    </div>`:''}
    <div class="slTwo">
      ${end('negative','负端','−','例如 厚涂','thick oil paint, visible impasto brushwork')}
      ${end('positive','正端','+','例如 水彩','transparent watercolor, soft pigment washes')}
    </div>
    ${text?`<div class="slLine"><label for="sl-scenes">中性场景</label></div>
      <textarea data-sl="scenes" id="sl-scenes" spellcheck="false" placeholder="a ceramic teapot on a wooden table&#10;a coastal town on a quiet morning">${esc(c.scenes)}</textarea>
      <small>每行一个场景，只写要保留的内容。程序会分别追加正负描述。建议换几种主体和构图。</small>`:
       `<div class="slGap">${slField('source','配对根目录','','选择包含 001、002 等子目录的文件夹','dir')}
        <div class="slTree">
         <div><strong>001 /</strong>　<span class="slNeg">negative.png</span>　<span class="slPos">positive.png</span></div>
         <div>可选　neutral.png　·　caption.txt</div>
        </div>
        <small>每组的图片要对齐，宽高比相同。支持 PNG、JPG、WebP 和 BMP。中性图用于学习相对变化。零档始终关闭滑块。</small>
        ${slField('fallback','共同描述','优先使用每组的 UTF-8 caption.txt。所有组都有描述文件时，这里可留空。','例如 a teapot on a wooden table')}
       </div>`}
    ${text||joint?sliderGroupPanel():''}
  </section>`;
}

function slDetails(key,label,body) {
  return `<details data-sld="${key}" ${sliderState[key]?'open':''}>
    <summary>${esc(label)}${icon('next')}</summary><div class="slGap">${body}</div></details>`;
}

function sliderSettings() {
  const c=sliderState.config;
  const modelOptions=devices.map(d=>[d.index, d.index+' · '+d.name.replace(/^NVIDIA (GeForce )?/,'')]);
  return `<section class="slSection">
    <div class="spread"><h2>训练设置</h2>${btn('slider:save','保存草稿','save','link')}</div>
    <div class="slGap">
     ${slField('name','滑块名称','','例如 wash-study-01')}
     ${slField('transformer','MOSS 底模','','','select')}
     <div class="slTwo">
      ${slField('steps','训练步数','','200')}
      ${slField('rank','Rank','','','select',['2','4','8','16','32','64'])}
     </div>
     <small>每步用正负两端共同更新一个 LoRA。Rank 决定可训练的参数量，越大越占显存。</small>
    </div>
    ${c.mode==='joint'?sliderShare():''}
    ${sliderAnchors()}
    ${slDetails('advanced','学习率、分辨率与训练层',`
      <div class="slTwo">
       ${slField('lr','学习率','每步更新的幅度。')}
       ${slField('size','分辨率','图片按面积和比例缩放。','','select',['256','384','512','640','768','1024'])}
       ${slField('seed','随机种子','固定顺序和噪声，不保证权重逐位相同。')}
       ${c.mode==='text'||c.anchorEnabled?slField('trajectory','轨迹步数',c.mode==='text'?'文本和启用的锚点从噪声向图像走的步数。':'仅用于锚点的中性轨迹，配对图沿用同一噪声时间。','','select',['4','6','8','12','16','24','32']):''}
      </div>
      ${slField('preset','训练层范围','轻量只训练注意力。标准同时学习前馈层。全层增加参数和显存。','','select',
       [['light','轻量 · 14 层注意力'],['balanced','标准 · 14 层注意力与前馈'],['full','全层 · 42 层注意力与前馈']])}
      <small>冻结底模，使用 BF16 计算与 FP32 AdamW。原有普通训练的加速开关不参与滑块任务。</small>`)}
    ${slDetails('resources','显卡、权重与输出目录',`
      ${slField('gpu_index','训练显卡','','','select',modelOptions)}
      ${slField('weights','权重根目录','包含 diffusion_models、text_encoders。图片模式还需要 vae。','','dir')}
      ${slField('output','输出目录','成品存到 sliders 子目录。修改此页路径不会改普通训练配置。','默认 runs','dir')}
      ${btn('slider:inherit','从训练配置同步以上三项','refresh','btn')}`)}
    <div class="slExport">${icon('layers')}<span>导出一个标准 LoRA 文件 <b>.safetensors</b></span></div>
    <div class="slActions">
      ${btn('slider:validate','检查方案','check','btn',job?'disabled':'')}
      ${btn('slider:train','开始训练','play','primary',job?'disabled':'')}
    </div>
    ${localStorage.getItem(sliderDraft)?btn('slider:restore','读取已保存的草稿','','link slRestore'):''}
  </section>`;
}

function sliderGuide() {
  return `<div class="slGuide">${slDetails('guide','怎么定义概念、准备素材和使用成品',`
    <div class="slSteps">
      <p><b>1　定义一条变化方向</b>例如负端厚涂、正端水彩。也可以做成年外貌由年轻到年长、表面由粗糙到光滑。先选一个属性，尽量保持其他内容一致。</p>
      <p><b>2　选择训练依据</b>底模能理解描述时用文本。难以描述的特征用配对图片。图文联合会给同一组图片加上文字方向，共用噪声时间。请先核对文字和图片是否一致。</p>
      <p><b>3　加载同一个文件</b>用支持 MOSS 和负权重的普通 LoRA 加载器。固定底模、提示词、种子和采样设置，先试 0，再比较 −0.5 与 +0.5，最后试两端。</p>
    </div>
    <p>多组描述适合用不同说法教同一条轴。文本模式为各组填写不同场景，图文联合用目录名指定哪几组图需要单独的描述。组权重调节学习时的损失，导出后仍只需调一个模型强度。</p>
    <p>如滑块改变了无关场景，可开启锚点保护。例如练人物年龄时，可用空旷的自然风景作为保护场景。锚点会额外训练，避免把目标概念和中性场景也锁住。</p>
    <div class="slRoute">模型强度　−1　负端方向　　 −0.5　　 0　原样　　 +0.5　　 +1　正端方向</div>
    <p>零档只关闭这个 LoRA。两端共用一个方向，无法保证任意两种风格都能准确复现，年龄也不对应精确岁数。其他 LoRA 仍会影响画面，建议先单独试，再逐个叠加。</p>`)}</div>`;
}

function sliderPlanSummary(r, compact=false) {
  const parts=[sliderModes[r.mode]||'滑块'];
  if (r.mode==='joint') parts.push(sliderTextShare(r.textPercent));
  if (r.mode!=='pairs' && r.groups) parts.push(`${r.groups} 个描述组`);
  if (!compact) {
    parts.push(r.mode==='text'?`${r.total} 个中性场景`:`${r.total} 组配对，含 ${r.neutral} 组中性图`);
  }
  if (r.anchors) parts.push(`${r.anchors} 条锚点${compact?'':' × '+r.anchorWeight}`);
  return parts.join('　·　');
}

function sliderHistory() {
  const entries=sliderState.history;
  if (!entries.length) return '';
  return `<div class="box slBox"><h2>最近导出</h2>${entries.map((r,i)=>`
    <div class="slRecord spread"><div class="grow"><b>${esc(r.name)}</b>
    <div class="cut">${esc(r.labels.negative)}　↔　${esc(r.labels.positive)}　·　${esc(r.steps)} 步${r.files?.lora?'':'　·　旧版分端权重'}</div>
    <small>${esc(sliderPlanSummary(r,true))}</small></div>
    ${btn('slider:show-'+i,'打开成品','folder','link')}</div>`).join('')}</div>`;
}

function sliderExample(r) {
  const x = r.example;
  if (!x) return '';
  const prompts=g=>`<div>−1　${esc(g.negative)}</div><div>　0　${esc(g.caption)}</div><div>+1　${esc(g.positive)}</div>`;
  const minimum=r.total*Number(r.trajectory||sliderState.config.trajectory);
  const groups=Array.isArray(x.groups)?x.groups:[];
  return `<div class="slExample">
    <b>${x.images?'第一组图片 · '+esc(x.group):'第一个场景的实际输入'}</b>
    ${x.images?`<div class="slThumbs">${[['negative','−1  负端'],['neutral','中性参考'],['positive','+1  正端']]
      .filter(([k])=>x.images[k]).map(([k,name])=>`<div><img alt="${name}" src="data:image/jpeg;base64,${esc(x.images[k])}">${name}</div>`).join('')}</div>`:''}
    ${r.mode==='pairs'?`<div>共同描述　${esc(x.caption)}</div>`:prompts(x)}
    ${x.anchor?`<div class="slPreviewAnchor">首条保护场景　${esc(x.anchor)}</div>`:''}
    ${groups.length?`<details class="slPreviewGroups">
      <summary>各描述组的首条输入 · 共 ${groups.length} 组${icon('next')}</summary>
      ${groups.map(g=>`<div class="slPreviewGroup">
        <b>${Number(g.id)===1?'描述组 1（主组）':'描述组 '+esc(g.id)}　·　${esc(g.count)} ${r.mode==='joint'?'个目录':'个场景'}　·　权重 ${esc(g.weight)}${g.group?'　·　'+esc(g.group):''}</b>
        ${prompts(g)}</div>`).join('')}</details>`:''}
    ${r.mode==='text'&&r.steps<minimum?`<small>训练 ${minimum} 步可覆盖全部场景的第一条完整轨迹。</small>`:''}
  </div>`;
}

function sliderStatus() {
  const {plan, result, error}=sliderState;
  // A resumed job may have been started before this WebView was opened.
  const r=result || plan;
  if (job?.act.startsWith('slider')) {
    const m=job.last||{}, step=m.step??job.resumeStep??0;
    const learning={text:'学习两端的文本差异', flow:'学习配对图片的两个端点', aligned:'学习相对中性图的变化',
      joint_flow:'图文联合 · 学习文字与图片两端',joint_aligned:'图文联合 · 学习文字与中性图的变化'};
    const losses=[['文字',m.loss_text],['图片',m.loss_image],['锚点',m.loss_anchor]]
      .filter(([,v])=>v!=null).map(([label,v])=>`<span>${label}　${fmt(v,6)}</span>`).join('');
    const status=job.pausing||job.cancel ? trainingProgress(job) :
      m.step ? learning[m.objective]||job.progress : job.progress;
    const explanation=m.step
      ? '损失表示当前预测与本步目标的差距。噪声和训练目标会变，不能用它判断滑块的视觉强弱。'
      : job.log?.trim().split('\n').at(-1)||'等待训练器输出';
    const part=job.act==='sliderTrain'?`<span>${esc(step)} / ${esc(job.steps)} 步</span>`:'';
    return `<div class="box slBox slLive">
      ${job.resumeId?`<div class="slResuming">${icon('play')}<b class="cut">${esc(job.name)}</b>按暂停时的设置继续</div>`:''}
      <div class="spread wrap"><h3>${esc(status)}</h3>${part}</div>
      ${job.act==='sliderTrain'?track(pct(step,job.steps)):''}
      ${estimateLine(job)}
      ${m.step&&losses?`<div class="slNumbers slRaw"><b>原始损失</b>${losses}</div>`:''}
      ${m.step?`<div class="slNumbers"><span>负端损失　${fmt(m.negative,6)}</span><span>正端损失　${fmt(m.positive,6)}</span>
      <span>单步　${fmt(m.step_time)} 秒</span><span>峰值分配　${fmt(m.vram_peak_alloc)} GiB</span></div>`:''}
      <small>${esc(explanation)}</small></div>`;
  }
  if (error) return `<div class="slFailure">${note(error,true)}${sliderState.logDir?btn('slider:log','打开本次日志','folder','link'):''}</div>`;
  if (!r) return '';
  const path=result?.target || r.target;
  return `<section class="box slBox slReady">
    <div class="spread"><div class="row">${icon('check')}<h3>${result?'概念滑块 LoRA 已导出':'方案检查通过'}</h3></div>${result?btn('slider:open','打开成品','folder','btn'):pill('尚未开始训练')}</div>
    <p>${result?esc(r.name)+'　·　':''}${esc(r.labels.negative)}　↔　${esc(r.labels.positive)}　·　共 ${r.steps} 步，${fmt(r.params/1e6,2)} M 参数</p>
    <p>${esc(sliderPlanSummary(r))}</p>
    <p>${esc(r.model)}　·　${esc(r.encoder)}${r.vae?'　·　'+esc(r.vae):''}</p>
    <div class="slPath">${esc(path)}&#92;${esc(r.filename)}　·　约 ${fmt(r.mib,1)} MiB</div>
    ${result?'':sliderExample(r)}
    ${result?`<small>文件已回读验证。用普通 LoRA 加载器调节模型强度，负值走左端，正值走右端。</small>`:`<small>已检查输入清单和底模结构，实际显存与成图效果需运行后确认。</small>`}
  </section>`;
}

function sliderProgress() {
  if ($('#slStatus')) $('#slStatus').innerHTML=sliderStatus();
}

function sliderLayout() {
  // The draft can be unrelated to a job resumed from another session.
  const resuming=job?.act==='sliderTrain' && job.resumeId;
  const status=`<div id="slStatus">${sliderStatus()}</div>`;
  if (resuming) return `<div class="slPage">
    ${status}${pausedPanel('slider')}<div id="slHistory">${sliderHistory()}</div>
  </div>`;
  return `<div class="slPage">
    ${pausedPanel('slider')}
    ${sliderState.result?status+sliderDial():sliderDial()+status}
    <div class="slMain box">
      <fieldset ${job?.act.startsWith('slider')?'disabled':''}>
        ${sliderMaterial()}${sliderSettings()}
      </fieldset>
      ${sliderGuide()}
    </div>
    <div id="slHistory">${sliderHistory()}</div>
  </div>`;
}

function sliderUpdateDial() {
  if (!$('#slRange')) return;
  const {value,config}=sliderState;
  $('#slRange').value=value;
  $('#slNeg').textContent=config.negativeLabel||'负端概念';
  $('#slPos').textContent=config.positiveLabel||'正端概念';
  $('#slReading').innerHTML=sliderReading();
}

function sliderInvalidate() {
  sliderState.plan=null;
  sliderState.result=null;
  sliderState.error='';
  sliderState.logDir='';
  sliderProgress();
}

function sliderCompleted(result) {
  sliderHistoryRevision++;
  sliderState.result=result;
  sliderState.history=[result,...sliderState.history.filter(x=>x.target!==result.target)].slice(0,8);
  toast('滑块训练完成。');
}

document.addEventListener('toggle',(e)=>{
  const key=e.target.dataset?.sld;
  if(key && e.target.isConnected) sliderState[key]=e.target.open;
},true);
document.addEventListener('input',(e)=>{
  const x=e.target;
  if (x.id==='slRange') {
    sliderState.value=Number(x.value);
    return sliderUpdateDial();
  }
  const key=x.dataset.sl;
  if (!key) return;
  const c=sliderState.config;
  if (key==='anchorEnabled') {
    c.anchorEnabled=x.checked;
    sliderInvalidate();
    draw();
    $('#sl-anchorEnabled')?.focus({preventScroll:true});
    return;
  }
  if (key==='textPercent') {
    c.textPercent=Number(x.value);
    const share=sliderTextShare(c.textPercent);
    x.style.setProperty('--share',c.textPercent+'%');
    x.setAttribute('aria-valuetext',share);
    $('#slShares').textContent=share;
  } else if (key.startsWith('groups.')) {
    const [,index,k]=key.split('.');
    c.groups[index][k]=x.value;
  } else {
    c[key]=x.value;
  }
  if (key==='weights') {
    sliderState.models=[];
    c.transformer='';
    $('#sl-transformer').innerHTML=sliderModelOptions();
  }
  sliderInvalidate();
  if (key.endsWith('Label')) sliderUpdateDial();
});
document.addEventListener('change',(e)=>{
  if (e.target.id==='slTemplate') sliderState.example=e.target.value;
  if(e.target.dataset.sl==='weights') sliderLoad();
});

async function sliderRun(training) {
  if (job) return toast('请等待当前任务完成。');
  const data=sliderRequest(),slider=data.slider;
  async function run(action) {
    job={act:action==='train'?'sliderTrain':'sliderPlan',state:'running',name:slider.name,
         steps:Number(slider.steps),progress:'正在准备',curve:[],log:''};
    updateStatus();
    draw();
    $('#slStatus')?.scrollIntoView({block:'nearest'});
    try {
      const result=await rpc(action,data,progress);
      if (action==='train') await finishTraining(result);
      return result;
    } catch (e) {
      sliderState.error=job.cancel?'已停止滑块任务。':e.message;
      sliderState.logDir=job.folder||'';
      throw e;
    } finally {
      job=null;
      updateStatus();
      draw();
    }
  }
  sliderInvalidate();
  try {
    const r=await run('validate');
    sliderState.plan=r;
    sliderProgress();
    if (!training) return toast('检查通过，尚未启动训练。');
    const confirm=ask('确认训练概念滑块 LoRA',
      [r.name+'　·　GPU '+r.gpu+'　·　'+r.model,
       '−1　'+r.labels.negative+'　 / 　0　原样　 / 　+1　'+r.labels.positive,
       sliderPlanSummary(r),
       '共 '+r.steps+' 步，Rank '+slider.rank+'。暂停可保存进度，停止会取消本次训练。',
       '导出一个标准 LoRA　'+r.filename,
       r.target].join('\n'),'开始训练');
    $('dialog form').insertAdjacentHTML('beforebegin', sliderExample(r));
    if (!await confirm) return;
    if (job) return toast('请等待当前任务完成。');
    data.confirmed=r.signature;
    await run('train');
  } catch (e) {
    sliderState.error ||= e.message;
    if (page!=='slider') toast(sliderState.error||e.message);
  } finally {
    if(page==='slider') {
      draw();
      if (sliderState.plan || sliderState.result || sliderState.error)
        $('#slStatus')?.scrollIntoView({block:'nearest'});
      else $('.pausedPanel')?.scrollIntoView({block:'start'});
    }
  }
}

// Pairs have no text endpoints. Joint examples keep the selected image path,
// and use a real folder name as an override, never a text scene as a path.
function sliderDemo(c,multiple) {
  const key=sliderState.example, sample=sliderExamples[key], joint=c.mode==='joint';
  const extra={
    style:['dense oil paint with raised brush marks','delicate translucent watercolor washes'],
    age:['a young adult in their mid twenties','an older adult in their mid sixties'],
    material:['solid oak with visible grain','polished steel with a reflective surface'],
    season:['a snowy winter landscape','a green summer landscape'],
    color:['a coat of blue paint','a coat of red paint'],
  };
  const scenes=sample.scenes.split('\n');
  const [negative,positive]=extra[key];
  const split=multiple?2:scenes.length;
  Object.assign(c,sample,{
    weight:'1',scenes:joint?'':scenes.slice(0,split).join('\n'),
    groups:multiple?[{negative,positive,scenes:joint?'001':scenes.slice(split).join('\n'),weight:'0.8'}]:[],
  });
  if (!c.name.trim() || Object.keys(sliderExamples).some(k=>c.name===k+'-study-01'))
    c.name=key+'-study-01';
  sliderState.groupPanel=multiple;
}

async function sliderAction(key) {
  const c=sliderState.config;
  if (['left','zero','right'].includes(key)) {
    sliderState.value={left:-1,zero:0,right:1}[key];
    return sliderUpdateDial();
  }
  if (key==='log') return rpc('open',{path:sliderState.logDir});
  if (key==='open') return rpc('open',{path:sliderState.result.target});
  if (key.startsWith('show-')) return rpc('open',{path:sliderState.history[+key.slice(5)].target});
  if (job?.act.startsWith('slider')) return;
  if (key==='validate' || key==='train') return sliderRun(key==='train');
  if (key==='save') {
    const materials={...sliderState.materials};
    delete materials[c.mode];
    localStorage.setItem(sliderDraft,JSON.stringify({...c,materials}));
    draw();
    return toast('已保存到本机滑块草稿，普通训练配置不变。');
  }
  if (key==='restore') {
    if (!await ask('读取滑块草稿','将替换本页输入内容，已完成的任务不受影响。','读取')) return;
    sliderReadDraft();
  } else if (key==='demo'||key==='groups-demo') {
    const multiple=key==='groups-demo';
    const populated=c.groups.length||['scenes','negativeLabel','positiveLabel','negative','positive'].some(k=>c[k]?.trim());
    const note=c.mode==='joint'?'将替换两端名称、描述和分组。图片目录及共同描述保持原样。':'将替换两端名称、描述、中性场景和分组。';
    if (populated&&!await ask(multiple?'填入多组示例':'填入示例',note,'填入')) return;
    sliderDemo(c,multiple);
    if (multiple&&c.mode==='joint') toast('示例指定了子目录 001，请改成你的实际目录名。');
  } else if (key==='group-add') {
    if (c.groups.length>=sliderMaxGroups) return toast('最多添加 63 个附加组。');
    c.groups.push(sliderGroup());
    sliderState.groupPanel=true;
  } else if (key.startsWith('group-remove-')) {
    const i=Number(key.slice('group-remove-'.length)),g=c.groups[i];
    if (!g) return;
    if ((g.negative||g.positive||g.scenes||g.weight!=='1') &&
       !await ask('移除描述组 '+(i+2),'将移除该组的描述和权重。原图和文件夹不会改动。','移除')) return;
    c.groups.splice(i,1);
    if (!c.groups.length) c.weight='1';
    sliderState.groupPanel=true;
  } else if (key.startsWith('pick-')) {
    const field=key.slice(5);
    const value=await rpc('browse',{path:c[field]||''});
    if (!value || c[field]===value) return;
    c[field]=value;
    if (field==='weights') {c.transformer=''; sliderState.models=[];}
  } else if (Object.hasOwn(sliderModes,key)) {
    if(key===c.mode) return;
    sliderState.materials[c.mode]=sliderInputs(c);
    Object.assign(c,sliderInputs(sliderState.materials[key]));
    c.mode=key;
    sliderState.groupPanel=c.groups.length>0;
  } else if (key==='inherit') {
    const {weights,output,gpu_index,transformer}=sliderDefaults();
    Object.assign(c,{weights,output,gpu_index,transformer});
  } else return;
  sliderInvalidate();
  draw();
  if (key==='group-add') {
    const i=c.groups.length-1;
    $('#sl-group-'+i)?.scrollIntoView({block:'nearest'});
    $('#sl-groups-'+i+'-negative')?.focus({preventScroll:true});
  }
  if(['inherit','restore','pick-weights'].includes(key)) sliderLoad();
}

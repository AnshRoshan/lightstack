const vm=require('node:vm'); const assert=require('node:assert/strict');
const fs=require('node:fs'); const path=require('node:path');
const {webcrypto,createHash}=require('node:crypto');
const html=fs.readFileSync(path.join(__dirname,'../src/lightstack/web/static/index.html'),'utf8');
const js=html.split('<script>')[1].split('</script>')[0].replace(/boot\(\);\s*$/, '');
const calls=[];const prompts=[];const downloads=[];const blobs=new Map();let fetchImpl;
class Node {
 constructor(name=''){this.name=name;this.children=[];this.dataset={};this.style={};this.listeners={};this.attributes={};this.className='';this.classList={add(){},remove(){}};this._text='';this._html='';this.setHTML=0;this.value='auto';this.disabled=false;this.scrollTop=0;this.scrollHeight=0;}
 set textContent(v){this._text=String(v);this._html=this._text.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
 get textContent(){return this._text}
 set innerHTML(v){this.setHTML++;this._html=String(v)}
 get innerHTML(){return this._html}
 appendChild(n){this.children.push(n);return n}
 append(...ns){this.children.push(...ns)}
 replaceChildren(...ns){this.children=ns}
 addEventListener(name,fn){this.listeners[name]=fn}
 setAttribute(k,v){this.attributes[k]=String(v)}
 focus(){this.focused=true;document.activeElement=this}
 click(){downloads.push({name:this.download,blob:blobs.get(this.href)})}
 remove(){}
 insertAdjacentHTML(_,s){this._html+=s}
 querySelector(s){if(s==='.bubble'){if(!this.bubble){this.bubble=new Node('bubble');bubbles.push(this.bubble)}return this.bubble} if(s==='.trace:last-of-type')return this.children.filter(x=>x.className==='trace').at(-1)||null;return null}
}
const map={};const bubbles=[];for(const s of ['#messages','#srcList','#mode','#status','#sysInfo','#modeDesc','#ask','#q','#send','#btnIndex','#idxLog','#idxPaths','#idxRecursive','#idxEnrich','#idxGraph','#btnCrawl','#crawlLog','#crawlUrl','#crawlDepth','#crawlMax','#citationInspector','#citationHeading','#citationDetail','#citationBack','#packetSelection','#packetToggle','#packetExport','#packetMessage','#packetIncludeAnswer','#recordAnswerPacket','#uploadFiles','#uploadAvailability','#uploadDrop','#uploadSelected','#uploadQueue','#uploadPreview','#uploadLog','#stageUploads','#indexUploads','#metadataFilters','#filterSummary','#filterError','#filterDocs','#filterKind','#filterStart','#filterEnd','#filterColStart','#filterColEnd','#filterLabel','#quotePanel','#quoteText','#quoteKind','#quoteLookup','#quoteStatus','#quoteHits','#sourceInventoryPicker','#sourceInventoryStatus','#refreshSourceInventory','#addInventorySource','#collectionFilters','#collectionSummary','#collectionPicker','#refreshCollections','#activateCollection','#clearCollection','#collectionInventoryStatus','#activeCollectionStatus','#collectionError','#refreshRecordedJobs','#recordedJobsStatus','#recordedJobsList'])map[s]=new Node(s);
map['#collectionPicker'].value='';
for(const s of ['#filterDocs','#filterKind','#filterStart','#filterEnd','#filterColStart','#filterColEnd','#filterLabel'])map[s].value='';
const document={body:new Node('body'),querySelector:s=>map[s]||new Node(s),querySelectorAll:()=>[],createElement:()=>new Node(),createTextNode:s=>{const n=new Node('text');n.textContent=s;return n},getElementById:()=>null};
const storage=new Map();const localStorage={getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v)};
const context={document,localStorage,crypto:{randomUUID:()=> 'session',subtle:webcrypto.subtle},fetch:(...a)=>{calls.push(a);return fetchImpl(...a)},prompt:s=>{prompts.push(s);return 'TEST-TOKEN'},TextDecoder,TextEncoder,Blob,Uint8Array,URL:{createObjectURL:blob=>{const url='blob:local-'+(downloads.length+1);blobs.set(url,blob);return url},revokeObjectURL:url=>blobs.delete(url)},setTimeout:fn=>fn(),JSON,Number,String,Array,Object,Error,console};context.globalThis=context;
vm.runInNewContext(js+'\nglobalThis.api={ask,boot,authorizedFetch,renderSources,refreshUploads,readMetadataFilter,refreshSourceInventory,inspectCitation,readCollectionScope,refreshCollections,refreshRecordedJobs,validRecordedJobs};',context);
const response=(status,contentType='application/json',body='')=>({status,ok:status>=200&&status<300,headers:{get:()=>contentType},body:contentType.startsWith('text/event-stream')?{getReader:()=>{let sent=false;return {read:async()=>{if(sent)return {done:true};sent=true;return {done:false,value:new TextEncoder().encode(body)}}}}}:null,json:async()=>JSON.parse(body||'{}')});
(async()=>{
 let statusCalls=0;fetchImpl=async(path,opts)=>{if(path==='/api/modes')return response(200,'application/json',JSON.stringify([{id:'auto',description:'auto'}]));if(path==='/api/status'){statusCalls++;if(statusCalls===1)return response(401);assert.equal(opts.headers.Authorization,'Bearer TEST-TOKEN');return response(200,'application/json',JSON.stringify({mode:'<img>',llm:{provider:'p',model:'m'},vector_chunks:2,cache_entries:null,memory:{sessions:null,turns:null},recall_entries:0}))}throw Error(path)};
 await context.api.boot();assert.ok(!calls.some(([url])=>['/api/sources','/api/collections','/api/ingestion-jobs'].includes(url)));assert.equal(statusCalls,2);assert.equal(prompts.length,1);assert.ok(map['#status'].textContent.includes('<img>'));assert.equal(map['#status'].setHTML,0);assert.equal(map['#sysInfo'].setHTML,0);
 const systemValue=(key)=>map['#sysInfo'].children.find(row=>row.children[0].textContent===key).children[1].textContent;
 assert.equal(systemValue('cache_entries'), ': not observed');
 assert.deepEqual(JSON.parse(systemValue('memory').slice(2)), {sessions:'not observed',turns:'not observed'});
 assert.equal(systemValue('recall_entries'), ': 0');
 const event=(x)=>'data: '+JSON.stringify(x)+'\n\n';
 fetchImpl=async(path,opts)=>{assert.equal(path,'/api/query');assert.equal(opts.headers.Authorization,'Bearer TEST-TOKEN');return response(200,'text/event-stream; charset=utf-8',event({type:'answer',delta:'draft'})+event({type:'done',answer:'final safe',citations:[{ref_id:'S1',title:'<script>oops</script>',source:'src',snippet:'safe'}]})+event({type:'answer',delta:'evil later'}))};
 await context.api.ask('q');assert.equal(bubbles.at(-1).textContent,'final safe');assert.equal(map['#srcList'].children.length,1);assert.equal(map['#srcList'].children[0].children[0].children[1].textContent,'<script>oops</script>');
 assert.equal(map['#srcList'].children[0].children[2].textContent,'File-level only');
 const locRows=[
   [{kind:'page',page:3},'Page 3'],
   [{kind:'slide',slide:5},'Slide 5'],
   [{kind:'section',section:'<script>Heading</script>'},'Section: <script>Heading</script>'],
   [{kind:'sheet',sheet:'Q4 <img>',start_row:3,end_row:9,start_col:26,end_col:28},'Sheet Q4 <img>!Z3:AB9'],
   [{kind:'sheet',sheet:'One',start_row:1,end_row:1,start_col:1,end_col:1},'Sheet One!A1'],
   [{kind:'csv',start_row:2,end_row:4,start_col:1,end_col:3},'CSV records 2-4 (A2:C4)'],
   [{kind:'page',page:0},'File-level only'],
   [{kind:'page',page:1000001},'File-level only'],
   [{kind:'section',section:'x'.repeat(257)},'File-level only'],
   [{kind:'section',section:'x\nY'},'File-level only'],
   [{kind:'page',page:'3'},'File-level only'],
   [{kind:'page',page:3,slide:1},'File-level only'],
   [{kind:'sheet',sheet:'Broken',start_row:5,end_row:2,start_col:1,end_col:1},'File-level only'],
   [null,'File-level only']
 ];
 context.api.renderSources(locRows.map(([locator],i)=>({ref_id:'S'+(i+1),source:'s',title:'t',locator})));
 for(let i=0;i<locRows.length;i++){
   const node=map['#srcList'].children[i].children[2];
   assert.equal(node.textContent,locRows[i][1]);
   assert.equal(node.setHTML,0);
 }

 const oldScope='a'.repeat(32), newScope='b'.repeat(32);
 const citations=(scope)=> [{ref_id:'S1',title:scope,source:'src',snippet:'<img src=x onerror=alert(1)>',locator:{kind:'page',page:2}}];
 for(const scope of [oldScope,newScope]){
   fetchImpl=async(path,opts)=>{assert.equal(path,'/api/query');assert.equal(JSON.parse(opts.body).inspect_citations,true);return response(200,'text/event-stream',event({type:'done',answer:'Evidence [S1] not [S99]. <script>unsafe</script>',citation_scope:scope,citations:citations(scope)}))};
   await context.api.ask('q');
 }
 const older=bubbles.at(-3).children[1], newer=bubbles.at(-1).children[1];
 assert.equal(older.type,'button'); assert.equal(bubbles.at(-3).setHTML,0);
 assert.ok(bubbles.at(-3).children[2].textContent.includes('[S99]'));
 fetchImpl=async(path,opts)=>{assert.equal(path,'/api/citations/'+oldScope+'/S1');assert.equal(opts.headers.Authorization,'Bearer TEST-TOKEN');return response(200,'application/json',JSON.stringify({scope:oldScope,kind:'recorded_excerpt',citation:citations(oldScope)[0]}))};
 await older.listeners.click();
 assert.equal(map['#citationHeading'].focused,true);
 assert.ok(map['#citationDetail'].textContent.includes(oldScope));
 assert.ok(map['#citationDetail'].textContent.includes('<img src=x onerror=alert(1)>'));
 assert.equal(map['#citationDetail'].setHTML,0);
 map['#citationBack'].listeners.click();
 assert.ok(older.focused);
 fetchImpl=async(path)=>{assert.equal(path,'/api/citations/'+newScope+'/S1');return response(410)};
 await newer.listeners.click();
 assert.ok(map['#citationDetail'].textContent.includes('stale'));
 let releaseOlder;
 fetchImpl=async(path)=>{
   if(path.includes(oldScope)) return new Promise(resolve=>{releaseOlder=resolve});
   return response(200,'application/json',JSON.stringify({scope:newScope,kind:'recorded_excerpt',citation:citations(newScope)[0]}));
 };
 const pendingOlder=older.listeners.click();
 await newer.listeners.click();
 releaseOlder(response(200,'application/json',JSON.stringify({scope:oldScope,kind:'recorded_excerpt',citation:citations(oldScope)[0]})));
 await pendingOlder;
 assert.ok(map['#citationDetail'].textContent.includes(newScope));
 assert.ok(!map['#citationDetail'].textContent.includes(oldScope));
 assert.ok(map['#packetSelection'].textContent.includes('S1'));
 fetchImpl=async(path)=>{assert.equal(path,'/api/citations/'+newScope+'/S2');return response(200,'application/json',JSON.stringify({scope:newScope,kind:'recorded_excerpt',citation:{...citations(newScope)[0],ref_id:'S2'}}))};
 await context.api.inspectCitation(newScope,'S2',newer);
 assert.ok(map['#packetSelection'].textContent.includes('S1'));
 map['#packetToggle'].listeners.click();
 assert.ok(map['#packetSelection'].textContent.includes('S2'));
 const hash=value=>createHash('sha256').update(value).digest('hex');
 const sortObject=value=>Array.isArray(value)?value.map(sortObject):value&&typeof value==='object'?
   Object.fromEntries(Object.keys(value).sort().map(k=>[k,sortObject(value[k])])):value;
 const canonical=value=>JSON.stringify(sortObject(value)).replace(/[\u007f-\uffff]/g,c=>'\\u'+c.charCodeAt(0).toString(16).padStart(4,'0'));
 const packet={version:'lightstack-recorded-evidence/v1',scope_fingerprint:hash('lightstack-evidence-turn/v1\0'+newScope),corpus_revision:'ready:'+'c'.repeat(32),recorded_profile_digest:'d'.repeat(64),notice:'Partial evidence packet: selected recorded excerpts only, not a complete answer. Recorded excerpt; original not checked. Document excerpts may contain sensitive content; review before sharing.',integrity:'sha256-canonical-json-v1 (not a signature)',evidence:['S1','S2'].map(ref=>({ref_id:ref,source_id:'D1',source_display:'sample.pdf',source_display_kind:'filename-only',locator:{kind:'page',page:2},excerpt:'é😀\u007f <img>'}))};
 packet.packet_digest=hash(canonical(packet));
 fetchImpl=async(path,opts)=>{assert.equal(path,'/api/evidence-packet');assert.deepEqual(JSON.parse(opts.body),{scope:newScope,refs:['S1','S2']});return response(200,'application/json',JSON.stringify(packet))};
 assert.equal(downloads.length,0);
 await map['#packetExport'].listeners.click();
 assert.equal(downloads.length,1);
 assert.equal(downloads[0].name,'lightstack-evidence.json');
 assert.equal(JSON.parse(await downloads[0].blob.text()).scope_fingerprint,packet.scope_fingerprint);
 assert.ok(!((await downloads[0].blob.text()).includes(newScope)));
 packet.evidence[0].excerpt='tampered';
 await map['#packetExport'].listeners.click();
 assert.equal(downloads.length,1);
 assert.ok(map['#packetMessage'].textContent.includes('could not be verified'));
 packet.evidence[0].excerpt='é😀\u007f <img>';
 const answerPacket={...packet,version:'lightstack-recorded-answer/v1',answer_included:true,answer_status:'included',recorded_citation_count:2,answer:'Exact answer [S1] and [S2].',notice:'Recorded terminal answer with its complete recorded citation snapshot. All recognized answer references are included; linkage is not factual verification or entailment. Recorded excerpt; original not checked. Answer and excerpts may contain sensitive content; review before sharing.'};
 delete answerPacket.packet_digest;
 answerPacket.packet_digest=hash(canonical(answerPacket));
 map['#packetIncludeAnswer'].checked=true;
 fetchImpl=async(path,opts)=>{assert.equal(path,'/api/evidence-packet');assert.deepEqual(JSON.parse(opts.body),{scope:newScope,refs:['S1','S2'],include_answer:true});return response(200,'application/json',JSON.stringify(answerPacket))};
 await map['#packetExport'].listeners.click();
 assert.equal(downloads.length,2);
 assert.equal(downloads[1].name,'lightstack-answer-evidence.json');
 assert.equal(JSON.parse(await downloads[1].blob.text()).answer,answerPacket.answer);
 assert.equal(map['#packetIncludeAnswer'].checked,false);
 const partial={...answerPacket,answer_included:false,answer_status:'selected_refs_incomplete',recorded_citation_count:3,notice:'Partial evidence packet: the requested recorded answer is omitted. Selected recorded excerpts only, not a complete answer. Recorded excerpt; original not checked. Document excerpts may contain sensitive content; review before sharing.'};
 delete partial.answer;delete partial.packet_digest;partial.packet_digest=hash(canonical(partial));
 map['#packetIncludeAnswer'].checked=true;
 fetchImpl=async()=>response(200,'application/json',JSON.stringify(partial));
 await map['#packetExport'].listeners.click();
 assert.equal(downloads.length,3);
 assert.ok(!Object.hasOwn(JSON.parse(await downloads[2].blob.text()),'answer'));
 assert.ok(map['#packetMessage'].textContent.includes('not all recorded citations were selected'));
 map['#recordAnswerPacket'].checked=true;map['#q'].value='record this answer';
 fetchImpl=async(path,opts)=>{assert.equal(path,'/api/query');assert.equal(JSON.parse(opts.body).record_answer_packet,true);return response(200,'text/event-stream',event({type:'done',answer:'Recorded answer',citations:[]}))};
 await map['#ask'].listeners.submit({preventDefault(){}});
 assert.equal(map['#recordAnswerPacket'].checked,false);
 fetchImpl=async(path,opts)=>{assert.equal(path,'/api/query');assert.ok(!Object.hasOwn(JSON.parse(opts.body),'record_answer_packet'));return response(200,'text/event-stream',event({type:'done',answer:'Ordinary answer',citations:[]}))};
 await context.api.ask('ordinary');

 map['#idxPaths'].value='fixture.docx';
 fetchImpl=async(path)=>{assert.equal(path,'/api/index');return response(200,'application/json',JSON.stringify({ok:true,indexed:1,skipped:0,chunks:1,partial_sources:1,textless_pdf_pages:0,warnings:['Office image content not extracted <img>']}))};
 await map['#btnIndex'].listeners.click();
 assert.ok(map['#idxLog'].textContent.includes('PARTIAL: 1 sources'));
 assert.ok(map['#idxLog'].textContent.includes('Office image content not extracted <img>'));
 assert.ok(!map['#idxLog'].textContent.includes('PDF pages'));
 assert.equal(map['#idxLog'].setHTML,0);
 map['#crawlUrl'].value='https://fixture.invalid';
 map['#crawlDepth'].value='1';
 map['#crawlMax'].value='2';
 fetchImpl=async(path)=>{assert.equal(path,'/api/crawl');return response(200,'application/json',JSON.stringify({ok:true,indexed:1,skipped:0,chunks:1,partial_sources:1,textless_pdf_pages:2,warnings:['Native PDF coverage is partial; OCR not performed.']}))};
 await map['#btnCrawl'].listeners.click();
 assert.ok(map['#crawlLog'].textContent.includes('2 PDF pages without usable text.'));
 assert.ok(map['#crawlLog'].textContent.includes('Native PDF coverage is partial; OCR not performed.'));
 assert.equal(map['#crawlLog'].setHTML,0);
 fetchImpl=async()=>response(200,'application/json',JSON.stringify({ok:true,indexed:1,skipped:0,chunks:1,partial_sources:1,textless_pdf_pages:1,ocr_attempted_pdf_pages:2,ocr_recovered_pdf_pages:1,warnings:['OCR attempted=2, recovered=1, empty=1.']}));
 await map['#btnCrawl'].listeners.click();
 assert.ok(map['#crawlLog'].textContent.includes('1 PDF page without usable text.'));
 assert.ok(map['#crawlLog'].textContent.includes('OCR attempted=2, recovered=1, empty=1.'));
 assert.ok(map['#crawlLog'].textContent.includes('OCR attempted on 2 PDF pages. Text recovered on 1 page (accuracy not verified).'));
 assert.ok(!map['#crawlLog'].textContent.includes('OCR not performed'));

 const stagedID='e'.repeat(32);
 let stagedRows=[], stageCalls=0,indexCalls=0,previewCalls=0;
 const previewBinding='a'.repeat(64);
 const selectedFile={name:'local file.txt',size:7};
 fetchImpl=async(path,opts)=>{
   if(path==='/api/uploads')return response(200,'application/json',JSON.stringify({enabled:true,available:true,index_allowed:true,max_files:3,max_file_bytes:64,preview_max_file_bytes:64,extensions:['.txt'],uploads:stagedRows}));
   if(path==='/api/uploads?filename=local%20file.txt'){
     stageCalls++;
     assert.equal(opts.headers['Content-Type'],'application/octet-stream');
     assert.equal(opts.body,selectedFile);
     stagedRows=[{upload_id:stagedID,filename:'local file.txt',bytes:7}];
     return response(200,'application/json',JSON.stringify(stagedRows[0]));
   }
   if(path==='/api/uploads/preview'){
     previewCalls++;
     assert.deepEqual(JSON.parse(opts.body),{upload_id:stagedID});
     return response(200,'application/json',JSON.stringify({upload_id:stagedID,filename:'local file.txt',indexed:false,scope:'parse-and-chunk-only',preview_binding:previewBinding,source_characters:7,observed_segments:1,chunks:1,located_chunks:1,unlocated_chunks:0,chunk_tokens:7,coverage:{known_partial:true},samples:[{ordinal:0,locator:{kind:'page',page:2},excerpt:'<img>',excerpt_truncated:false}]}));
   }
   if(path==='/api/uploads/index'){
     indexCalls++;
     assert.deepEqual(JSON.parse(opts.body),{upload_ids:[stagedID],preview_bindings:{[stagedID]:previewBinding}});
     stagedRows=[];
     return response(200,'application/json',JSON.stringify({ok:true,indexed:1,skipped:0}));
   }
   throw Error(path);
 };
 await context.api.refreshUploads();
 map['#uploadDrop'].listeners.drop({preventDefault(){},dataTransfer:{files:[selectedFile]}});
 assert.equal(stageCalls,0);
 assert.equal(indexCalls,0);
 assert.ok(map['#uploadSelected'].textContent.includes('local file.txt'));
 await map['#stageUploads'].listeners.click();
 assert.equal(stageCalls,1);assert.equal(indexCalls,0);
 assert.equal(map['#indexUploads'].disabled,true);
 const firstPreview=map['#uploadQueue'].children[0].children[2];
 assert.equal(firstPreview.attributes['aria-label'],'Preview staged file local file.txt');
 assert.equal(map['#uploadQueue'].children[0].children[1].attributes['aria-label'],'Discard staged file local file.txt');
 firstPreview.focus();
 await firstPreview.listeners.click();
 assert.equal(document.activeElement,map['#uploadPreview']);
 assert.match(html, /id="uploadPreview"[^>]*tabindex="-1"/);
 assert.equal(previewCalls,1);assert.equal(indexCalls,0);
 assert.ok(map['#uploadPreview'].textContent.includes('Preview only (not indexed)'));
 assert.ok(map['#uploadPreview'].textContent.includes('Page 2'));
 assert.ok(map['#uploadPreview'].textContent.includes('<img>'));
 assert.equal(map['#uploadPreview'].setHTML,0);
 // A delayed response must never steal focus after the user moves elsewhere.
 let completePreview;
 const previousFetch=fetchImpl;
 fetchImpl=(path,opts)=>path==='/api/uploads/preview'?new Promise(resolve=>{completePreview=resolve}):previousFetch(path,opts);
 const refreshPreview=map['#uploadQueue'].children[0].children[2];
 assert.equal(refreshPreview.attributes['aria-label'],'Refresh preview staged file local file.txt');
 refreshPreview.focus();
 const pendingPreview=refreshPreview.listeners.click();
 assert.equal(document.activeElement,map['#uploadPreview']);
 map['#q'].focus();
 completePreview(response(500));
 await pendingPreview;
 assert.equal(document.activeElement,map['#q']);
 assert.ok(map['#uploadPreview'].textContent.includes('unavailable'));
 fetchImpl=previousFetch;
 const checked=map['#uploadQueue'].children[0].children[0].children[0];
 checked.checked=true;checked.listeners.change();
 assert.equal(map['#indexUploads'].disabled,false);
 await map['#indexUploads'].listeners.click();
 assert.equal(indexCalls,1);
 assert.equal(map['#uploadQueue'].children.length,0);
 // Discarding a focused row moves focus to the persistent live status.
 stagedRows=[{upload_id:stagedID,filename:'local file.txt',bytes:7}];
 fetchImpl=async(path,opts)=>{
   if(path==='/api/uploads')return response(200,'application/json',JSON.stringify({enabled:true,available:true,index_allowed:true,max_files:3,max_file_bytes:64,preview_max_file_bytes:64,extensions:['.txt'],uploads:stagedRows}));
   if(path==='/api/uploads/discard'){assert.deepEqual(JSON.parse(opts.body),{upload_id:stagedID});stagedRows=[];return response(200)}
   throw Error(path);
 };
 await context.api.refreshUploads();
 const discard=map['#uploadQueue'].children[0].children[1];
 discard.focus(); await discard.listeners.click();
 assert.equal(document.activeElement,map['#uploadLog']);
 assert.match(html, /id="uploadLog"[^>]*tabindex="-1"/);
 assert.ok(map['#uploadLog'].textContent.includes('discarded'));
 assert.equal(indexCalls,1);

 assert.equal(context.api.readMetadataFilter(),null);
 map['#filterDocs'].value='docB, docA';
 map['#filterDocs'].listeners.input();
 assert.ok(map['#filterSummary'].textContent.includes('configured'));
 assert.throws(()=>context.api.readMetadataFilter(),/explicit/);
 map['#mode'].value='hybrid';
 map['#filterKind'].value='page';map['#filterStart'].value='2';map['#filterEnd'].value='5';
 const filter=context.api.readMetadataFilter();
 assert.deepEqual(JSON.parse(JSON.stringify(filter)),{doc_ids:['docB','docA'],locator:{kind:'page',start:2,end:5}});
 map['#filterDocs'].value='../private';
 assert.throws(()=>context.api.readMetadataFilter(),/exact document IDs/);
 map['#filterDocs'].value='docB, docA';
 fetchImpl=async(path,opts)=>{
   assert.equal(path,'/api/query');
   assert.deepEqual(JSON.parse(opts.body).metadata_filter,JSON.parse(JSON.stringify(filter)));
   return response(200,'text/event-stream',event({type:'error',code:'metadata_filter_unavailable',message:'unsafe'}));
 };
 await context.api.ask('filtered query',filter);
 assert.ok(bubbles.at(-1).textContent.includes('Metadata-filtered retrieval unavailable'));
 assert.ok(!bubbles.at(-1).textContent.includes('unsafe'));

 // Manual inventory refresh is authenticated, display-only, and not a query.
 const inventoryReport={scope:'committed_manifest_only',state:'ready',source_count:2,sources:[
   {doc_id:'doc-C',display_name:'fixture.pdf',display_title:'<img>title',declared_chunks:3,extraction:{status:'known_partial'}},
   {doc_id:'doc-D',display_name:'same.pdf',display_title:'same.pdf',declared_chunks:1,extraction:{status:'unknown'}},
 ]};
 const beforeInventoryCalls=calls.length;
 fetchImpl=async(url,opts)=>{
   assert.equal(url,'/api/sources');assert.equal(opts.headers.Authorization,'Bearer TEST-TOKEN');
   return response(200,'application/json',JSON.stringify(inventoryReport));
 };
 await map['#refreshSourceInventory'].listeners.click();
 assert.equal(calls.length,beforeInventoryCalls+1);
 assert.equal(map['#sourceInventoryPicker'].children.length,3);
 const inventoryOption=map['#sourceInventoryPicker'].children[1];
 assert.equal(inventoryOption.value,'doc-C');assert.ok(inventoryOption.textContent.includes('<img>title'));
 assert.ok(inventoryOption.textContent.includes('known partial extraction'));assert.equal(inventoryOption.setHTML,0);
 map['#sourceInventoryPicker'].value='doc-C';map['#sourceInventoryPicker'].listeners.change();
 assert.equal(map['#addInventorySource'].disabled,false);
 map['#addInventorySource'].listeners.click();
 assert.equal(map['#filterDocs'].value,'docB, docA, doc-C');assert.equal(map['#mode'].value,'hybrid');
 assert.equal(calls.length,beforeInventoryCalls+1);assert.ok(map['#filterSummary'].textContent.includes('configured'));
 map['#addInventorySource'].listeners.click();assert.ok(map['#filterError'].textContent.includes('already selected'));
 map['#sourceInventoryPicker'].value='../private';map['#sourceInventoryPicker'].listeners.change();
 assert.equal(map['#addInventorySource'].disabled,true);map['#addInventorySource'].listeners.click();
 assert.equal(map['#filterDocs'].value,'docB, docA, doc-C');
 map['#filterDocs'].value=Array.from({length:16},(_,i)=>'id'+i).join(',');
 map['#sourceInventoryPicker'].value='doc-D';map['#sourceInventoryPicker'].listeners.change();map['#addInventorySource'].listeners.click();
 assert.ok(map['#filterError'].textContent.includes('At most 16'));
 map['#filterDocs'].value='doc-C';

 // An older response cannot repopulate a picker after a newer disabled/failing refresh.
 let releaseInventory;
 fetchImpl=async()=>new Promise(resolve=>{releaseInventory=resolve});
 const oldInventory=context.api.refreshSourceInventory();
 fetchImpl=async()=>response(404);
 await context.api.refreshSourceInventory();
 releaseInventory(response(200,'application/json',JSON.stringify(inventoryReport)));
 await oldInventory;
 assert.ok(map['#sourceInventoryStatus'].textContent.includes('disabled'));
 assert.equal(map['#sourceInventoryPicker'].children.length,1);
 assert.equal(map['#filterDocs'].value,'doc-C');

 fetchImpl=async()=>response(200,'application/json',JSON.stringify(inventoryReport));
 await context.api.refreshSourceInventory();
 fetchImpl=async(url)=>{assert.equal(url,'/api/index');return response(200,'application/json',JSON.stringify({ok:true,indexed:1,skipped:0,chunks:2}))};
 await map['#btnIndex'].listeners.click();
 assert.ok(map['#sourceInventoryStatus'].textContent.includes('may have changed'));
 assert.equal(map['#sourceInventoryPicker'].disabled,true);
 assert.equal(map['#filterDocs'].value,'doc-C');

 fetchImpl=async()=>response(200,'application/json',JSON.stringify({...inventoryReport,sources:[inventoryReport.sources[0],{...inventoryReport.sources[1],doc_id:'../private'}]}));
 await context.api.refreshSourceInventory();
 assert.equal(map['#sourceInventoryPicker'].children.length,1);
 assert.ok(map['#sourceInventoryStatus'].textContent.includes('unavailable'));


 // Exact quote UI needs an explicitly selected current inventory revision; no background lookup or alternate query.
 assert.equal(map['#quotePanel'].hidden,true);
 const quoteRev='ready:'+'c'.repeat(32), quote='<svg>🧪';
 fetchImpl=async(url)=>{assert.equal(url,'/api/sources');return response(200,'application/json',JSON.stringify({...inventoryReport,ready_revision:quoteRev}))};
 await context.api.refreshSourceInventory();
 assert.equal(map['#quotePanel'].hidden,false);
 map['#quoteText'].value=quote;map['#quoteKind'].value='chunk';map['#quoteText'].listeners.input();
 assert.equal(map['#quoteLookup'].disabled,true);
 map['#sourceInventoryPicker'].value='doc-C';map['#sourceInventoryPicker'].listeners.change();
 assert.equal(map['#quoteLookup'].disabled,false);
 const quoteReport={scope:'complete-bounded-current-stored-records-only',original_checked:false,
   offset_convention:'zero-based-half-open-unicode-codepoints-in-each-stored-record',document_id:'doc-C',ready_revision:quoteRev,
   record_kind:'chunk',occurrences:[{record_id:'record',locator:{kind:'section',section:'<img>'},start_codepoint:1,end_codepoint:7}]};
 fetchImpl=async(url,opts)=>{assert.equal(url,'/api/quotes/lookup');assert.equal(opts.headers.Authorization,'Bearer TEST-TOKEN');
   assert.deepEqual(JSON.parse(opts.body),{document_id:'doc-C',ready_revision:quoteRev,record_kind:'chunk',quote});
   return response(200,'application/json',JSON.stringify(quoteReport))};
 await map['#quoteLookup'].listeners.click();
 assert.ok(map['#quoteStatus'].textContent.includes('Original file not checked'));
 assert.ok(map['#quoteHits'].children[0].textContent.includes('<img>'));assert.equal(map['#quoteHits'].children[0].setHTML,0);
 let releaseQuote;fetchImpl=async()=>new Promise(resolve=>{releaseQuote=resolve});
 const oldQuote=map['#quoteLookup'].listeners.click();
 map['#sourceInventoryPicker'].value='doc-D';map['#sourceInventoryPicker'].listeners.change();
 releaseQuote(response(200,'application/json',JSON.stringify(quoteReport)));await oldQuote;
 assert.equal(map['#quoteHits'].children.length,0);
 fetchImpl=async()=>response(409);await map['#quoteLookup'].listeners.click();
 assert.equal(map['#sourceInventoryPicker'].value,'');assert.equal(map['#quoteLookup'].disabled,true);
 assert.equal(map['#filterDocs'].value,'doc-C');

 // Explicit collection picker never defaults, broadens, uses history or activates stale rows.
 for (const field of ['#filterDocs','#filterKind','#filterStart','#filterEnd','#filterColStart','#filterColEnd','#filterLabel']) map[field].value='';
 const id='col_'+'a'.repeat(32),other='col_'+'b'.repeat(32);
 const collectionReport={scope:'local_collection_manifest_only_not_acl',collection_count:2,collections:[
   {collection_id:id,name:'Review scope',version:1,source_count:1,missing_source_count:0,membership_status:'manifest_ready'},
   {collection_id:other,name:'Stale scope',version:2,source_count:2,missing_source_count:1,membership_status:'stale'}
 ]};
 let beforeCollections=calls.length;
 fetchImpl=async(url,opts)=>{assert.equal(url,'/api/collections');assert.equal(opts.headers.Authorization,'Bearer TEST-TOKEN');return response(200,'application/json',JSON.stringify(collectionReport))};
 await map['#refreshCollections'].listeners.click();
 assert.equal(calls.length,beforeCollections+1);
 assert.equal(context.api.readCollectionScope(),null);
 assert.equal(map['#collectionPicker'].children[2].disabled,true);
 map['#collectionPicker'].value=other;map['#collectionPicker'].listeners.change();map['#activateCollection'].listeners.click();
 assert.equal(context.api.readCollectionScope(),null);
 map['#collectionPicker'].value=id;map['#collectionPicker'].listeners.change();map['#activateCollection'].listeners.click();
 map['#mode'].value='lexical';
 assert.equal(context.api.readCollectionScope().collection_version,1);
 assert.equal(calls.length,beforeCollections+1);
 assert.equal(map['#activeCollectionStatus'].setHTML,0);
 fetchImpl=async(url,opts)=>{
   assert.equal(url,'/api/query');
   const body=JSON.parse(opts.body);
   assert.equal(body.collection_id,id);assert.equal(body.collection_version,1);assert.equal(body.use_cache,false);
   assert.ok(!Object.hasOwn(body,'session_id'));assert.ok(!Object.hasOwn(body,'metadata_filter'));
   return response(200,'text/event-stream',event({type:'error',code:'collection_scope_unavailable',message:'unsafe'}));
 };
 map['#q'].value='scoped question';
 await map['#ask'].listeners.submit({preventDefault(){}});
 assert.ok(bubbles.at(-1).textContent.includes('Selected collection unavailable'));
 assert.throws(()=>context.api.readCollectionScope(),/reselect/);
 beforeCollections=calls.length;
 map['#q'].value='cannot broaden';
 await map['#ask'].listeners.submit({preventDefault(){}});
 assert.equal(calls.length,beforeCollections);assert.equal(map['#q'].value,'cannot broaden');
 map['#activateCollection'].listeners.click();
 assert.throws(()=>context.api.readCollectionScope(),/reselect/);
 const currentReport={...collectionReport,collections:[{...collectionReport.collections[0],version:3},collectionReport.collections[1]]};
 fetchImpl=async()=>response(200,'application/json',JSON.stringify(currentReport));
 await context.api.refreshCollections();
 assert.throws(()=>context.api.readCollectionScope(),/reselect/);
 map['#collectionPicker'].value=id;map['#collectionPicker'].listeners.change();map['#activateCollection'].listeners.click();
 assert.equal(context.api.readCollectionScope().collection_version,3);
 map['#filterDocs'].value='doc-C';assert.throws(()=>context.api.readCollectionScope(context.api.readMetadataFilter()),/combined/);
 map['#filterDocs'].value='';map['#mode'].value='auto';assert.throws(()=>context.api.readCollectionScope(),/explicit/);
 map['#mode'].value='lexical';
 let releaseCollections;
 fetchImpl=async()=>new Promise(resolve=>{releaseCollections=resolve});
 const pendingCollections=context.api.refreshCollections();
 fetchImpl=async()=>response(404);
 await context.api.refreshCollections();
 releaseCollections(response(200,'application/json',JSON.stringify(currentReport)));
 await pendingCollections;
 assert.equal(map['#collectionPicker'].children.length,1);
 assert.throws(()=>context.api.readCollectionScope(),/reselect/);
 map['#clearCollection'].listeners.click();
 assert.equal(context.api.readCollectionScope(),null);
 fetchImpl=async(url,opts)=>{const body=JSON.parse(opts.body);assert.equal(body.session_id,'session');assert.ok(!Object.hasOwn(body,'collection_id'));return response(200,'text/event-stream',event({type:'done',answer:'unscoped now',citations:[]}))};
 map['#q'].value='explicit unscoped'; await map['#ask'].listeners.submit({preventDefault(){}});
 assert.equal(bubbles.at(-1).textContent,'unscoped now');

 // Recorded jobs appear only on explicit refresh, never mutate or claim liveness.
 const recorded={kind:'lightstack-recorded-ingestion-jobs/v1',status:'recorded',jobs:[
   {job_id:'1'.repeat(32),recorded_state:'running',publication_review_pending:true,
    progress:{total:2,terminal:1,queued:0,running:1,succeeded:1,failed:0,interrupted:0,cancelled:0}}
 ],counts:{jobs:1,selected_files:2,publication_reviews_pending:1,queued:0,running:1,succeeded:0,failed:0,interrupted:0,cancelled:0},
 scope:'Recorded local state, not readiness',current_index_ready:null,executor_liveness_verified:false};
 const jobsBefore=calls.length;
 fetchImpl=async(url,opts)=>{assert.equal(url,'/api/ingestion-jobs');assert.equal(opts.headers.Authorization,'Bearer TEST-TOKEN');assert.ok(!opts.method||opts.method==='GET');return response(200,'application/json',JSON.stringify(recorded));};
 await map['#refreshRecordedJobs'].listeners.click();
 assert.equal(calls.length,jobsBefore+1);assert.equal(map['#recordedJobsList'].children.length,1);
 const jobRow=map['#recordedJobsList'].children[0];
 assert.ok(jobRow.textContent.includes('liveness unverified'));assert.ok(jobRow.textContent.includes('publication review pending'));assert.equal(jobRow.setHTML,0);
 fetchImpl=async()=>response(200,'application/json',JSON.stringify({...recorded,jobs:[{...recorded.jobs[0],source_path:'/private'}]}));
 await context.api.refreshRecordedJobs();
 assert.equal(map['#recordedJobsList'].children.length,0);assert.ok(map['#recordedJobsStatus'].textContent.includes('unavailable'));
 let releaseJobs;
 fetchImpl=async()=>new Promise(resolve=>{releaseJobs=resolve});
 const pendingJobs=context.api.refreshRecordedJobs();
 fetchImpl=async()=>response(403);
 await context.api.refreshRecordedJobs();
 releaseJobs(response(200,'application/json',JSON.stringify(recorded)));
 await pendingJobs;
 assert.equal(map['#recordedJobsList'].children.length,0);assert.ok(map['#recordedJobsStatus'].textContent.includes('token'));

 fetchImpl=async()=>response(500,'application/json','{"detail":"SECRET"}');await context.api.ask('q2');assert.equal(bubbles.at(-1).textContent,'Query unavailable. Check the local server logs.');assert.equal(map['#srcList'].children.length,0);
 fetchImpl=async()=>response(200,'text/event-stream',event({type:'error',message:'SECRET'}));await context.api.ask('q3');assert.equal(bubbles.at(-1).textContent,'Query failed. Check the local server logs.');
 fetchImpl=async()=>response(200,'text/event-stream',event({type:'answer',delta:'partial'}));await context.api.ask('q4');assert.equal(bubbles.at(-1).textContent,'Query interrupted before completion.');
 let n=0;fetchImpl=async()=>{n++;return response(403)};await context.api.authorizedFetch('/api/status');assert.equal(n,1);assert.equal(prompts.length,1);
 console.log('UI source synthetic auth/status/SSE checks: PASS')
})().catch(e=>{console.error(e);process.exitCode=1});

const vm=require('node:vm'); const assert=require('node:assert/strict');
const fs=require('node:fs'); const path=require('node:path');
const html=fs.readFileSync(path.join(__dirname,'../src/lightstack/web/static/index.html'),'utf8');
const js=html.split('<script>')[1].split('</script>')[0].replace(/boot\(\);\s*$/, '');
const calls=[];const prompts=[];let fetchImpl;
class Node {
 constructor(name=''){this.name=name;this.children=[];this.dataset={};this.style={};this.listeners={};this.className='';this.classList={add(){},remove(){}};this._text='';this._html='';this.setHTML=0;this.value='auto';this.disabled=false;this.scrollTop=0;this.scrollHeight=0;}
 set textContent(v){this._text=String(v);this._html=this._text.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
 get textContent(){return this._text}
 set innerHTML(v){this.setHTML++;this._html=String(v)}
 get innerHTML(){return this._html}
 appendChild(n){this.children.push(n);return n}
 append(...ns){this.children.push(...ns)}
 replaceChildren(...ns){this.children=ns}
 addEventListener(name,fn){this.listeners[name]=fn}
 setAttribute(){}
 focus(){this.focused=true}
 insertAdjacentHTML(_,s){this._html+=s}
 querySelector(s){if(s==='.bubble'){if(!this.bubble){this.bubble=new Node('bubble');bubbles.push(this.bubble)}return this.bubble} if(s==='.trace:last-of-type')return this.children.filter(x=>x.className==='trace').at(-1)||null;return null}
}
const map={};const bubbles=[];for(const s of ['#messages','#srcList','#mode','#status','#sysInfo','#modeDesc','#ask','#q','#send','#btnIndex','#idxLog','#idxPaths','#idxRecursive','#idxEnrich','#idxGraph','#btnCrawl','#crawlLog','#crawlUrl','#crawlDepth','#crawlMax','#citationInspector','#citationHeading','#citationDetail','#citationBack','#uploadFiles','#uploadAvailability','#uploadDrop','#uploadSelected','#uploadQueue','#uploadPreview','#uploadLog','#stageUploads','#indexUploads','#metadataFilters','#filterSummary','#filterError','#filterDocs','#filterKind','#filterStart','#filterEnd','#filterColStart','#filterColEnd','#filterLabel'])map[s]=new Node(s);
for(const s of ['#filterDocs','#filterKind','#filterStart','#filterEnd','#filterColStart','#filterColEnd','#filterLabel'])map[s].value='';
const document={querySelector:s=>map[s]||new Node(s),querySelectorAll:()=>[],createElement:()=>new Node(),createTextNode:s=>{const n=new Node('text');n.textContent=s;return n},getElementById:()=>null};
const storage=new Map();const localStorage={getItem:k=>storage.get(k)||null,setItem:(k,v)=>storage.set(k,v)};
const context={document,localStorage,crypto:{randomUUID:()=> 'session'},fetch:(...a)=>{calls.push(a);return fetchImpl(...a)},prompt:s=>{prompts.push(s);return 'TEST-TOKEN'},TextDecoder,JSON,Number,String,Array,Object,Error,console};context.globalThis=context;
vm.runInNewContext(js+'\nglobalThis.api={ask,boot,authorizedFetch,renderSources,refreshUploads,readMetadataFilter};',context);
const response=(status,contentType='application/json',body='')=>({status,ok:status>=200&&status<300,headers:{get:()=>contentType},body:contentType.startsWith('text/event-stream')?{getReader:()=>{let sent=false;return {read:async()=>{if(sent)return {done:true};sent=true;return {done:false,value:new TextEncoder().encode(body)}}}}}:null,json:async()=>JSON.parse(body||'{}')});
(async()=>{
 let statusCalls=0;fetchImpl=async(path,opts)=>{if(path==='/api/modes')return response(200,'application/json',JSON.stringify([{id:'auto',description:'auto'}]));if(path==='/api/status'){statusCalls++;if(statusCalls===1)return response(401);assert.equal(opts.headers.Authorization,'Bearer TEST-TOKEN');return response(200,'application/json',JSON.stringify({mode:'<img>',llm:{provider:'p',model:'m'},vector_chunks:2}))}throw Error(path)};
 await context.api.boot();assert.equal(statusCalls,2);assert.equal(prompts.length,1);assert.ok(map['#status'].textContent.includes('<img>'));assert.equal(map['#status'].setHTML,0);assert.equal(map['#sysInfo'].setHTML,0);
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
 await map['#uploadQueue'].children[0].children[2].listeners.click();
 assert.equal(previewCalls,1);assert.equal(indexCalls,0);
 assert.ok(map['#uploadPreview'].textContent.includes('Preview only (not indexed)'));
 assert.ok(map['#uploadPreview'].textContent.includes('Page 2'));
 assert.ok(map['#uploadPreview'].textContent.includes('<img>'));
 assert.equal(map['#uploadPreview'].setHTML,0);
 const checked=map['#uploadQueue'].children[0].children[0].children[0];
 checked.checked=true;checked.listeners.change();
 assert.equal(map['#indexUploads'].disabled,false);
 await map['#indexUploads'].listeners.click();
 assert.equal(indexCalls,1);
 assert.equal(map['#uploadQueue'].children.length,0);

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

 fetchImpl=async()=>response(500,'application/json','{"detail":"SECRET"}');await context.api.ask('q2');assert.equal(bubbles.at(-1).textContent,'Query unavailable. Check the local server logs.');assert.equal(map['#srcList'].children.length,0);
 fetchImpl=async()=>response(200,'text/event-stream',event({type:'error',message:'SECRET'}));await context.api.ask('q3');assert.equal(bubbles.at(-1).textContent,'Query failed. Check the local server logs.');
 fetchImpl=async()=>response(200,'text/event-stream',event({type:'answer',delta:'partial'}));await context.api.ask('q4');assert.equal(bubbles.at(-1).textContent,'Query interrupted before completion.');
 let n=0;fetchImpl=async()=>{n++;return response(403)};await context.api.authorizedFetch('/api/status');assert.equal(n,1);assert.equal(prompts.length,1);
 console.log('UI source synthetic auth/status/SSE checks: PASS')
})().catch(e=>{console.error(e);process.exitCode=1});

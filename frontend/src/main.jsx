import React,{useState,useEffect,useRef} from 'react'
import {createRoot} from 'react-dom/client'
import {PawPrint,ScanLine,ChartNoAxesColumn,History,ImagePlus,Upload,ShieldCheck,Cat,Dog,ArrowRight,RotateCcw,LoaderCircle,Trash2,Sun,Moon,Check} from 'lucide-react'
import '@fontsource-variable/manrope'
import './style.css'

const names=['Bengal','Beagle','Ragdoll','Samoyède']
const sample=i=>'/api/example/'+i
const pct=n=>(100*n).toFixed(2).replace('.',',')+' %'
function Gallery({ids,choose}){
 return <div className="gallery">
 <svg viewBox="0 0 500 520" aria-hidden="true"><g fill="none" stroke="currentColor" strokeWidth="4" strokeLinecap="round">
 <path d="M350 75q56 0 57 65m-13-16 13 17 15-19M74 380q-8 62 82 70m-17-16 18 16-22 10"/>
 <path d="M49 107 28 96m36-5-9-24m27 8 3-19M426 449l20 15m-38 0 7 22"/>
 </g><path fill="#ffb433" d="M440 28q0 39 36 42-36 0-36 42 0-42-36-42 36-3 36-42"/></svg>
 {[0,1].map(i=><button key={i} className={'print p'+i} onClick={()=>choose(i)} disabled={!ids.includes(i)} aria-label={'Analyser '+names[i]}>
 {ids.includes(i)?<img src={sample(i)} alt={names[i]}/>:i?<Dog size={130}/>:<Cat size={130}/>}
 <span>{i?<Dog/>:<Cat/>}{i?'Chien':'Chat'}</span></button>)}
 <div className="seal"><PawPrint size={43} fill="currentColor"/></div></div>
}
function App(){
 const [page,nav]=useState(0),[dark,theme]=useState(false),[info,setInfo]=useState(null)
 const [items,history]=useState([]),[result,show]=useState(null),[busy,wait]=useState(false)
 const [error,warn]=useState(''),[over,drag]=useState(false),input=useRef()
 useEffect(()=>{fetch('/api/info').then(r=>r.json()).then(setInfo).catch(()=>warn('API indisponible. Relancez le serveur.'))},[])
 async function analyze(file){
  if(busy||!file)return
  warn('');wait(true);show(null)
  try{
   if(typeof file==='number'||typeof file==='string'){
    const i=Number(file),res=await fetch(sample(i))
    if(!res.ok)throw Error('Exemple indisponible.')
    file=new File([await res.blob()],names[i]+'.jpg',{type:'image/jpeg'})
   }
   if(file.size>10485760)throw Error('Choisissez une photo de 10 Mo maximum.')
   const form=new FormData();form.append('file',file)
   const res=await fetch('/api/predict',{method:'POST',body:form})
   const data=await res.json()
   if(!res.ok)throw Error(typeof data.detail==='string'?data.detail:'Photo invalide.')
   const item={name:file.name,url:URL.createObjectURL(file),label:data.label,time:new Date().toLocaleTimeString('fr-FR')}
   if(items.length>=12)URL.revokeObjectURL(items.at(-1).url)
   history([item,...items.slice(0,11)]);show(item)
  }catch(e){warn(e instanceof TypeError?'Connexion impossible. Vérifiez le serveur.':e.message)}
  finally{wait(false)}
 }
 const choose=i=>analyze(String(i))
 const m=info?.metrics
 return <div className={dark?'dark shell':'shell'}>
 <header><div className="wrap flex items-center justify-between flex-wrap gap-3">
 <button className="brand" onClick={()=>nav(0)}><i><PawPrint fill="white"/></i>PetVision</button>
 <nav>{['Analyse','Historique','Performances'].map((n,i)=>{const Icon=[ScanLine,History,ChartNoAxesColumn][i];return <button key={n} aria-pressed={page===i} onClick={()=>nav(i)}><Icon size={17}/>{n}</button>})}</nav>
 <button className="theme" aria-label="Changer de thème" onClick={()=>theme(!dark)}>{dark?<Sun/>:<Moon/>}</button>
 </div></header>
 <main className="wrap">
 {page===0?<div className="hero">
 <section>
 <div className="eyebrow"><ScanLine size={17}/> Classification d’images</div>
 <h1>Chat ou <em>chien ?</em></h1>
 <p>Déposez une photo et laissez PetVision identifier votre compagnon en quelques secondes.</p>
 <input hidden ref={input} type="file" accept="image/jpeg,image/png" onChange={e=>{analyze(e.target.files[0]);e.target.value=''}}/>
 {result?<div className="result" aria-live="polite"><img src={result.url} alt="Photo analysée"/><div><small><Check size={16}/> Résultat</small><h2>{result.label}</h2><button className="primary" onClick={()=>show(null)}><RotateCcw size={16}/>Nouvelle analyse</button></div></div>:
 <button className={'drop '+(over?'over':'')} disabled={busy} onDragOver={e=>{e.preventDefault();drag(true)}} onDragLeave={()=>drag(false)} onDrop={e=>{e.preventDefault();drag(false);analyze(e.dataTransfer.files[0])}} onClick={()=>input.current.click()}>
 {busy?<><LoaderCircle className="animate-spin"/>Analyse en cours…</>:<>
 <i><ImagePlus size={30}/></i><strong>Glissez votre photo ici</strong><small>JPG ou PNG · 10 Mo maximum</small>
 <span className="primary"><Upload size={18}/>Choisir une photo</span></>}</button>}
 {error&&<div role="alert">{error}</div>}
 {info?.examples.length>0&&<div className="samples flex items-center gap-3"><b>Essayer avec</b>{info.examples.map(i=><button key={i} title={names[i]} onClick={()=>choose(i)}><img src={sample(i)} alt={names[i]}/></button>)}</div>}
 </section>
 <Gallery ids={info?.examples||[]} choose={choose}/>
 </div>:page===1?<section className="sub"><h2>Historique</h2><p>Les 12 dernières analyses de cet onglet disparaissent au rechargement.</p>
 {items.length?<><button className="clear" onClick={()=>{items.forEach(i=>URL.revokeObjectURL(i.url));history([]);show(null)}}><Trash2 size={16}/>Tout effacer</button>
 {items.map(i=><button className="row" key={i.url} onClick={()=>{show(i);nav(0)}}><img src={i.url} alt=""/><span className="truncate flex-1 text-left">{i.name}</span><b>{i.label}</b>{i.time}<ArrowRight size={16}/></button>)}</>:<button className="primary" onClick={()=>nav(0)}>Analyser une photo <ArrowRight size={16}/></button>}</section>:
 <section className="sub"><h2>Performances</h2>{m?<><p>Oxford-IIIT Pet · {info.size.toLocaleString('fr-FR')} photos de test · SVM</p>
 <div className="stats">{[['Exactitude',pct(m.accuracy)],['Précision chien',pct(m.precision)],['Rappel chien',pct(m.recall)],['AUC',m.auc.toFixed(4).replace('.',',')]].map(([n,v])=><div key={n}>{n}<h3>{v}</h3></div>)}</div>
 <h3>Matrice de confusion</h3><table><thead><tr><th>Classe réelle</th><th>Prédit chat</th><th>Prédit chien</th></tr></thead><tbody>{m.confusion.map((row,i)=><tr key={i}><th>{i?'Chien':'Chat'}</th>{row.map((v,j)=><td className={i===j?'hit':''} key={j}>{v}</td>)}</tr>)}</tbody></table>
 <p>Ces mesures décrivent le jeu de test. Le modèle choisit toujours entre chat et chien, même si aucun animal n’est visible.</p></>:<p>Mesures indisponibles</p>}</section>}
 </main>
 <footer className="wrap"><span><ShieldCheck size={17}/>Vos photos restent sur cet appareil</span><button onClick={()=>nav(2)}>Modèle SVM <ArrowRight size={15}/></button></footer>
 </div>
}
createRoot(document.getElementById('root')).render(<App/>)

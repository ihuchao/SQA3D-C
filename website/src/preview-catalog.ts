export type Track='V1'|'V2'|'V3'|'V4';
export const names:Record<string,string>={den:'Density',res:'Resolution',jit:'Jitter',gho:'Ghost',crp:'Crop'};
export const severity=['Mild','Moderate','Severe'];
export type Entry={id:string;families:string[];levels:number[];order:string[]};
export type Member={family:string;level:number};
export const combo=(e:Entry)=>e.families.join('-');
export const title=(key:string)=>key.split('-').map(f=>names[f]).join(' + ');

// Decode only IDs actually present in the frozen catalog; never construct a
// setting ID from UI text. Membership in a web preview is a separate lookup.
export function compound(id:string):Entry{
  const match=/^c([2-5])__([a-z1-3-]+)__o-([a-z-]+)$/.exec(id);
  if(!match)throw Error('Malformed registry ID');
  const tokens=match[2].split('-'),families=tokens.map(t=>t.slice(0,-1)),levels=tokens.map(t=>Number(t.at(-1))),order=match[3].split('-');
  if(tokens.length!==Number(match[1])||new Set(families).size!==tokens.length||
    tokens.some((t,i)=>!names[families[i]]||!/^[a-z]{3}[123]$/.test(t))||
    order.length!==tokens.length||new Set(order).size!==tokens.length||order.some(f=>!families.includes(f)))throw Error('Invalid registry members');
  return {id,families,levels,order};
}
export function combinations(rows:Entry[],k:number){
  const order=Object.keys(names);
  return [...new Set(rows.filter(e=>e.families.length===k).map(combo))].sort((a,b)=>{
    const rank=(key:string)=>key.split('-').map(f=>order.indexOf(f)).join('');
    return rank(a).localeCompare(rank(b));
  });
}

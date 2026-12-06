import {readFileSync,writeFileSync} from 'node:fs';
writeFileSync('dist/NOTICES.txt',['three','lucide','astro'].map(p=>p+'\n'+readFileSync('node_modules/'+p+'/LICENSE','utf8')).join('\n')+'\n'+readFileSync('../LICENSE','utf8'));

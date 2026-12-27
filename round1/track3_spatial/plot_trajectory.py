"""Run python plot_trajectory.py from Track 3. Requires matplotlib and pyvis."""
import json
import sys
from pathlib import Path
from collections import defaultdict
from statistics import mean

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'starter'), str(ROOT / '.viz_deps')]
from world_model import WorldModel
from matplotlib.figure import Figure

OUT = ROOT / 'outputs' / 'visual'
ink, blue, green, red, amber, grey = '#17324a','#246bd1','#008367','#c53f46','#bf6506','#69798a'


def replay(records):
    model = WorldModel()
    for record in records:
        model.update_world_model(record)
        yield model.get_map()


def positions(m):
    points = defaultdict(list)
    for h in m['pose_history']:
        p = h['pose']
        if p:
            points[h['room']].append((p['x'], p['y']))
    return {r: tuple(map(mean, zip(*pts))) for r, pts in points.items()}


def revisions(m):
    for d in m['doorways']:
        for c in d['history']:
            if c['field'] == 'traversability' and c['old'] == 'open':
                yield c['source'], d, c


def picture(m, name, title):
    fig = Figure(figsize=(14, 9), facecolor='#f5f8fb')
    ax = fig.add_axes([.065,.1,.59,.78])
    fig.text(.055,.93,title,fontsize=23,weight='bold',color=ink)
    hist = m['pose_history']
    fig.text(.055,.89,f"TRACK 03     /     Through observation {hist[-1]['step']:02}     /     Measured poses and estimated positions",color=grey)
    ax.set_aspect('equal',adjustable='datalim')
    ax.set(xlabel='East (m)',ylabel='North (m)')
    ax.grid(color='#e7edf3')
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    centers = positions(m)
    for room,(x,y) in centers.items():
        ax.text(x,y-.55,room,ha='center',va='top',color=ink,weight='bold')
    ax.scatter(*zip(*centers.values()),s=220,facecolors='none',edgecolors=ink)
    for i,h in enumerate(hist):
        p = h['pose']
        if not p:
            continue
        xy = p['x'],p['y']
        ax.scatter(*xy,color=blue,s=18,zorder=3)
        if i and hist[i-1]['room'] != h['room'] and hist[i-1]['pose']:
            q = hist[i-1]['pose']
            ax.annotate('',xy,(q['x'],q['y']),arrowprops=dict(arrowstyle='-|>',color=blue,alpha=.56,lw=1.6))
        if i in (0,len(hist)-1):
            ax.scatter(*xy,s=130,color=green if not i else red,marker='*',zorder=5)
    def line(y,s,color=ink,size=10):
        fig.text(.69,y,s,color=color,fontsize=size,family='monospace')
    line(.84,'START   /   green star',green)
    line(.81,'LATEST  /   red star',red)
    line(.78,'Circles mark mean room poses',grey)
    if name == 'trajectory':
        line(.72,'STEP   ROOM   HEADING   ACTION',blue)
        for i,h in enumerate(hist):
            a = h['action'].get('action','START').split('_')[0]
            fail = h['outcome'].get('status') == 'failed'
            line(.69-i*.026,f"{h['step']:02}     {h['room']:6} {h['pose']['heading']:9} {h['outcome'].get('reason') if fail else a}",red if fail else ink)
        for r,(x,y) in centers.items():
            steps = ', '.join(str(h['step']) for h in hist if h['room']==r)
            ax.text(x,y+.65,steps,ha='center',color=blue,fontsize=9)
    elif name == 'belief_revision':
        line(.71,'DIRECTIONAL DOOR REVISIONS',ink,13)
        for i,(t,d,c) in enumerate(sorted(revisions(m),key=lambda v:v[0])):
            a,b = d['room_id'],d['destination']
            color = red if c['new']=='blocked' else grey
            line(.65-i*.12,f"{t:02}  {a} > {b}   open > {c['new']}",color)
            line(.62-i*.12,c['reason'].replace('_',' '),grey)
            ax.annotate('',centers[b],centers[a],arrowprops=dict(arrowstyle='-|>',connectionstyle='arc3,rad=.27',color=color,lw=2,ls='--'))
        line(.19,'Blue shows earlier movement.',blue)
        line(.16,'Dashed arrows show door beliefs.',grey)
    else:
        line(.72,'ID   OBJECT           ROOM   LAST SEEN',blue)
        labels=[]
        for i,o in enumerate(m['objects'],1):
            x,y = o['xy']
            if name == 'object_map':
                past = [e['xy'] for e in o['history'] if 'xy' in e][:-1]
                if past:
                    ax.scatter(*zip(*past),s=32,facecolors='none',edgecolors=amber,alpha=.7)
            color = dict(known=green,inferred=amber).get(o['current_location_status'],grey)
            line(.68-i*.034,f"{i:02}   {o['label']:16} {o['location']:6} {o['last_seen_step']:02}",color)
            ax.scatter(x,y,s=35,color=color,zorder=4)
            for dx,dy in [(0,.5),(.52,0),(-.52,0),(0,-.5),(.55,.5),(-.55,.5),(.6,-.5),(-.6,-.5),(0,1)]:
                pt=x+dx,y+dy
                occupied = labels + list(centers.values()) + [(a,b-.65) for a,b in centers.values()]
                if all(abs(pt[0]-a)>.47 or abs(pt[1]-b)>.42 for a,b in occupied):
                    break
            labels.append(pt)
            ax.update_datalim([pt])
            ax.annotate(str(i),(x,y),pt,ha='center',va='center',fontsize=9,color='white',bbox=dict(boxstyle='circle,pad=.23',fc=color,ec='none'),arrowprops=dict(arrowstyle='-',color=color),zorder=6)
        line(.14,'Hollow orange = earlier sightings' if name=='object_map' else 'Location belief',grey)
        for j,(label,color) in enumerate([('Known',green),('Inferred',amber),('Unknown',grey)]):
            fig.text(.69+j*.085,.105,label,color=color,weight='bold')
    ax.margins(.17)
    fig.text(.055,.025,'Arrows connect successive room visits. Paths between measurements and room boundaries are unknown.',color=grey)
    fig.savefig(OUT/(name+'.png'),dpi=180)


def main():
    frames = list(replay(map(json.loads,(ROOT/'observations.jsonl').read_text().splitlines())))
    if not frames:
        raise ValueError('No observations')
    OUT.mkdir(exist_ok=True,parents=True)
    for name,title in [('trajectory','Robot trajectory'),('object_map','Object sightings and route'),('map_final','Final spatial beliefs'),('belief_revision','Door access over time')]:
        picture(frames[-1],name,title)
    if len(frames)>=10:
        picture(frames[9],'map_first_10','First ten observations')
    interactive(frames)


def graph(m):
    from pyvis.network import Network
    from math import cos, sin, pi
    net = Network(directed=True,cdn_resources='in_line')
    groups = defaultdict(list)
    for o in m['objects']:
        groups[o['location']].append(o)
    details = {}
    for r,(x,y) in positions(m).items():
        x,y = x*150,-y*150
        current = r==m['current_room']
        details[r] = dict(visits=[h for h in m['pose_history'] if h['room']==r],
                          exits=[d for d in m['doorways'] if d['room_id']==r])
        net.add_node(r,label=r+('  /  robot' if current else ''),x=x,y=y,
                     color=blue if current else ink,shape='box',font={'color':'white','size':24},
                     title='Observations: '+', '.join(str(h['step']) for h in details[r]['visits']))
        for i,o in enumerate(groups[r]):
            a = (i+.5)*2*pi/len(groups[r])
            key = o['id']
            details[key] = o
            color = {'known':green,'inferred':amber}.get(o['current_location_status'],grey)
            net.add_node(key,label=o['label'].replace('_',' '),shape='dot',size=15,color=color,
                         x=x+192*cos(a),y=y+192*sin(a),font={'size':19},
                         title=f"{key} | confidence {o.get('detector_confidence')} | last seen {o['last_seen_step']} | identity {o['identity_status']}")
            net.add_edge(r,key,color='#b3c2cd',arrows='',width=1)
    for d in m['doorways']:
        if d['destination'] is None:
            continue
        state = d['traversability']
        net.add_edge(d['room_id'],d['destination'],color={'open':green,'blocked':red}.get(state,grey),
                     dashes=state!='open',width=4,title=d['direction']+' / '+state+' / destination '+d['destination_status'],
                     smooth={'type':'curvedCW','roundness':.12})
    for rel in m['scene_graph']['relationships']:
        status = rel['belief']['status']
        net.add_edge(rel['source_id'],rel['target_id'],label=rel['type'],title=status,
                     color={'known':green,'inferred':amber,'contradicted':red}.get(status,grey),
                     dashes=status!='known',arrows='' if rel['symmetric'] else 'to',
                     smooth={'type':'curvedCW','roundness':.22})
    return dict(nodes=net.nodes,edges=net.edges,details=details,history=m['pose_history'])


def interactive(frames):
    import pyvis
    lib = Path(pyvis.__file__).parent/'templates/lib/vis-9.1.2'
    template = (ROOT/'semantic.html').read_text(encoding='utf8')
    data = json.dumps([graph(m) for m in frames]).replace('<',r'\u003c')
    page = template.replace('__DATA__',data).replace('__CSS__',(lib/'vis-network.css').read_text(encoding='utf8')).replace('__JS__',(lib/'vis-network.min.js').read_text(encoding='utf8'))
    (OUT/'semantic_house.html').write_text(page,encoding='utf8')


if __name__ == '__main__':
    main()

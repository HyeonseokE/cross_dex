import pickle, sys
for p in sys.argv[1:]:
    d = pickle.load(open(p, 'rb'))
    al = d['action_layout']; al = eval(al) if isinstance(al, str) else al
    print(p.split('/')[-1], al.get('robot_joint_names')[:10], len(al.get('robot_joint_names')), 'jp', len(d['episodes'][0]['states'][0]['articulation']['robot']['joint_position'][0]))

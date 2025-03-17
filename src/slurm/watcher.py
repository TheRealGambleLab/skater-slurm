import yaml
import pickle
import logging
import subprocess
import numpy as np
import pandas as pd

from time import sleep
from uuid import uuid4
from pathlib import Path
from collections import deque, defaultdict

from formats import GeneSimple
from annotate import unpack_genome

def submit_sbatch(partition:str,name:str,mem:str,time:str,cpu:int,out_path:Path,cmd:str) -> subprocess.CompletedProcess:
	batch_command = f"#!/bin/bash\n#SBATCH -p {partition}\n#SBATCH --job-name={name}\n#SBATCH --mem={mem}\n#SBATCH --time={time}\n#SBATCH --cpus-per-task={cpu}\n#SBATCH --open-mode=append\n#SBATCH --output={out_path.resolve()}\n{cmd}"
	proc = subprocess.run(['echo', '-e',batch_command], check=True,text=True,capture_output=True)
	output = subprocess.run(['sbatch'],input=proc.stdout,capture_output=True,text=True)
	return output

class Task:
	def __init__(self,proc:str,name:str,run:int=0):
		self.type = proc # 'load', 'compile', or 'run'
		self.name = name # Gene or Event name
		self.run = run # replicate number
		self.id = str(uuid4())[:8]
		self.attempt = 0 # First attempt
	
class JobStatusError(Exception): pass

def task_status(tasks:list[Task],username) -> tuple[list[Task],list[Task]]: # Change tasks to linked list and update flag for tasks (look at deletion O)
	completed = []
	pending = []
	# Get queue
	try: output = subprocess.run(['squeue','-u',username,'--format=%j'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
	except (subprocess.CalledProcessError, TimeoutError): return completed,tasks
	
	for x in tasks:
		if f"{x.name}_{x.id}" not in output.stdout: 
			completed.append(x)
		else:
			pending.append(x)
	return completed,pending

def check_load(gene:str,slurm_path:Path) -> tuple[list[str],list[str]]:
	path = slurm_path / f"load.{gene}.out"
	if not path.exists(): raise JobStatusError('Job Failed')
	with open(path) as file:
		for line in file: pass
	temp = line[:-1].split('\t')
	if temp[0] == 'True': 
		if ';' in temp[1]:
			temp = temp[1].split(';')
			return [i for i in temp[0].split(',') if len(i)>0],[i for i in temp[1].split(',') if len(i)>0]
		else:
			return temp[1].split(','),[]
	else: raise JobStatusError(line[:-1])

def check_compile(event:str,slurm_path:Path) -> str:
	path = slurm_path / f"compile.{event}.out"
	if not path.exists(): 
		raise JobStatusError('Job Failed')
	with open(path) as file:
		for line in file: pass

	if line == 'True\n': return event
	else: raise JobStatusError(line[:-1])

def check_run(gene:str,run:int,slurm_path:Path) -> float:
	path = slurm_path / f"run.{gene}_{run}.out"
	if not path.exists(): raise JobStatusError('Job Failed')
	with open(path) as file:
		for line in file: pass

	try:
		temp = line[:-1].split('\t')
		rss = float(temp[1])
		return rss
	except (IndexError, ValueError): raise JobStatusError(line[:-1])

def get_usage(cluster_config:dict,retries:int=3) -> tuple[int,int,int]:
	x_0 = cluster_config['max_jobs'][0]
	x_1 = cluster_config['max_jobs'][1]
	x_2 = cluster_config['max_jobs'][2]
	attempt = 0
	while attempt < retries:
		try:
			output = subprocess.run(['squeue','-u',cluster_config['user'],'--format=%P'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
			x_0 -= len(output.stdout.split(cluster_config['partition'][0]))-1
			x_1 -= len(output.stdout.split(cluster_config['partition'][1]))-1
			x_2 -= len(output.stdout.split(cluster_config['partition'][2]))-1
			return x_0,x_1,x_2
		except (subprocess.CalledProcessError, TimeoutError):
			sleep(5)
			attempt += 1
	raise TimeoutError('Squeue failed to respond')
			
def submit_queue(cmd:str,tasks:list[Task],load_queue:deque[Task],compile_queue:deque[Task],run_queue:deque[Task],config_path:Path,log_dir:Path,cluster_config:dict) -> tuple[list[Task],deque[Task],deque[Task],deque[Task]]:
	# Determine remaining partition usage
	x_0,x_1,x_2 = get_usage(cluster_config)

	for _ in range(min(x_0,len(load_queue))):
		x = load_queue.popleft()
		submit_sbatch(cluster_config['partition'][0],f"{x.name}_{x.id}",cluster_config['mem'][0],cluster_config['time_limit'][0],cluster_config['cpu'][0],(log_dir/(f'load.{x.name}.out')).resolve(),f"{cmd} load --gene {x.name} --config {config_path.resolve()}\n")
		x.attempt += 1
		tasks.append(x)
	
	for _ in range(min(x_1,len(compile_queue))):
		x = compile_queue.popleft()
		submit_sbatch(cluster_config['partition'][1],f"{x.name}_{x.id}",cluster_config['mem'][1],cluster_config['time_limit'][1],cluster_config['cpu'][1],(log_dir/(f'compile.{x.name}.out')).resolve(),f"{cmd} compile --event {x.name} --config {config_path.resolve()}\n")
		x.attempt += 1
		tasks.append(x)
	
	for _ in range(min(x_2,len(run_queue))):
		x = run_queue.popleft()
		submit_sbatch(cluster_config['partition'][2],f"{x.name}_{x.id}",cluster_config['mem'][2],cluster_config['time_limit'][2],cluster_config['cpu'][2],(log_dir/(f'run.{x.name}_{x.run}.out')).resolve(),f"{cmd} run --gene {x.name} --run {x.run} --config {config_path.resolve()}\n")
		x.attempt += 1
		tasks.append(x)

	return tasks,load_queue,compile_queue,run_queue

def status_check(gene_list:list[str],status:dict) -> str:
	n_failed = 0
	n_event = 0
	n_error = 0
	n_diverged = 0
	n_complete = 0
	n_missing = 0
	for g in gene_list:
		if g in status['failed']: n_failed += 1
		elif g in status['event']: n_event += 1
		elif g in status['error']: n_error += 1
		elif g in status['diverged']: n_diverged += 1
		elif g in status['complete']: n_complete += 1
		else: n_missing += 1
	status_string =  f"failed: {n_failed}\tevent: {n_event}\terror: {n_error}\tdiverged: {n_diverged}\tcomplete: {n_complete}\tmissing: {n_missing}"
	return status_string

def task_loop(cmd:str,config:dict,log_dir:Path,function_dir:Path,temp_dir:Path,config_path:Path,gene_list:list[str],load_queue:deque,compile_queue:deque,run_queue:deque,status:dict[str,set],compiled_events:set,failed_events:set,event2gene:dict[str,list[str]],gene2event:dict[str,list[str]],optional2gene:dict[str,list[str]],gene2optional:dict[str,list[str]],run_tracker:dict[str,np.ndarray]) -> dict[str,set]:
	logger = logging.getLogger('__main__')
	
	# Initialize task list
	tasks = []

	# Submit queue to slurm
	tasks,load_queue,compile_queue,run_queue = submit_queue(cmd,tasks,load_queue,compile_queue,run_queue,config_path,log_dir,config['cluster'])

	# Loop
	counter = 0
	while len(tasks) > 0:
		# Check for newly completed jobs
		completed,tasks = task_status(tasks,config['cluster']['user'])

		if len(completed) == 0:
			if counter > 16:
				logger.info(status_check(gene_list,status))
				logger.info('timeout')
				quit() # NOTE: CHANGE TO BREAK DEPENDING ON EXIT CRITERIA
			sleep(min(2**counter,3600))
			counter += 1
		else:
			counter = 0

		# Parse completed tasks
		for x in completed:
			#  Get details of completed tasks
			if x.type == 'compile': # NOTE: UPDATE THIS LINE
				try:
					compile_status = check_compile(x.name,log_dir)
					# Add event to compiled events set
					compiled_events.add(x.name)
					logger.info('compiled\t'+x.name)

					# Find genes that required this event
					temp:list[str] = []
					if x.name in event2gene.keys():
						for gene in event2gene.pop(x.name):
							gene2event[gene].remove(x.name)
							temp.append(gene)
					
					# Find genes that could use this event
					if x.name in optional2gene.keys():
						for gene in optional2gene.pop(x.name):
							gene2optional[gene].remove(x.name)
							temp.append(gene)
					
					for gene in list(set(temp)):
						remaining = 0
						if gene in gene2event.keys(): remaining += len(gene2event[gene])
						if gene in gene2optional.keys(): remaining += len(gene2optional[gene])
						if remaining == 0:
							for i in range(config['cluster']['num_runs']): run_queue.append(Task('run',gene,i))
							if gene in gene2event.keys(): del gene2event[gene]
							if gene in gene2optional.keys(): del gene2optional[gene]
							run_tracker[gene] = np.zeros(config['cluster']['num_runs'])

				except JobStatusError as err: # Failed
					if x.attempt >= 3 or 'Some of the step tasks have been OOM Killed' in err.args[0] or 'maximum recursion depth exceeded while calling a Python object' in err.args[0]:
						# Update status of event as failed
						logger.info(f"failed\t{x.name}\t{err.args[0]}")
						failed_events.add(x.name)
						
						# Delete failed function compilation
						(function_dir/f"{x.name}.py").unlink(missing_ok=True)

						# Update gene list
						if x.name in event2gene.keys():
							for gene in event2gene.pop(x.name):
								status['event'].add(gene)
								gene2event[gene].remove(x.name)
								for event in gene2event.pop(gene):
									event2gene[event].remove(gene)
								if config['cluster']['purge']: 
									(temp_dir/f"{gene}.gene").unlink(missing_ok=True)

						# Submit genes for which this event is optional
						if x.name in optional2gene.keys():
							for gene in optional2gene.pop(x.name):
								gene2optional[gene].remove(x.name)
								remaining = 0
								if gene in gene2event.keys(): remaining += len(gene2event[gene])
								if gene in gene2optional.keys(): remaining += len(gene2optional[gene])
								if remaining == 0:
									for i in range(config['cluster']['num_runs']): run_queue.append(Task('run',gene,i))
									if gene in gene2event.keys(): del gene2event[gene]
									if gene in gene2optional.keys(): del gene2optional[gene]
									run_tracker[gene] = np.zeros(config['cluster']['num_runs'])
					else:
						logger.info(f"recompile\t{x.name}\t{err.args[0]}")
						compile_queue.appendleft(x)
			
			elif x.type == 'load': # Loading
				# Find slurm file to check output status of run
				try:
					load_status = check_load(x.name,log_dir)
					logger.info(f"loaded\t{x.name}")

					# Check required events
					valid = True
					incomplete_events = []
					for e in load_status[0]:
						if e in failed_events or len(e) > 225:
							valid = False
							status['event'].add(x.name)
						elif e not in compiled_events:
							if config['files']['write_events']:
								incomplete_events.append(e)
							elif (function_dir/f"{e}.py").exists():
								incomplete_events.append(e)
							else:
								valid = False
								status['event'].add(x.name)
					
					# Check optional events
					incomplete_optional = []
					for e in load_status[1]:
						if e in failed_events or len(e) > 225:
							continue
						elif e not in compiled_events:
							if config['files']['write_events']:
								incomplete_optional.append(e)
							elif (function_dir/f"{e}.py").exists():
								incomplete_optional.append(e)

					if valid:
						if len(incomplete_events) > 0:
							# Add to dictionary:
							gene2event[x.name] = incomplete_events
							for e in incomplete_events:
								if e not in event2gene.keys(): 
									event2gene[e] = [x.name]
									compile_queue.append(Task('compile',e))
								else: event2gene[e].append(x.name)
						
						if len(incomplete_optional) > 0:
							# Add to dictionary:
							gene2optional[x.name] = incomplete_optional
							for e in incomplete_optional:
								if e not in optional2gene.keys(): 
									optional2gene[e] = [x.name]
									compile_queue.append(Task('compile',e))
								else: optional2gene[e].append(x.name)

						if len(incomplete_events) == 0 and len(incomplete_optional) == 0:
							for i in range(config['cluster']['num_runs']): run_queue.append(Task('run',x.name,i))
							run_tracker[x.name] = np.zeros(config['cluster']['num_runs'])

				except JobStatusError as err:
					logger.info(f"failed\t{x.name}\t{err.args[0]}")
					status['failed'].add(x.name)
			
			elif x.type == 'run': # Optimizer
				try:
					run_status = check_run(x.name,x.run,log_dir)
					logger.info(f"ran\t{x.name}\t{x.run}")
					run_tracker[x.name][x.run] = run_status

					temp = run_tracker[x.name]
					if all(temp != 0): # Check if all runs are concluded
						# Check if converged
						if np.sum(temp - min(temp) < 0.001*min(temp)) > 2: # Best RSS has been replicated (0.1% threshold)
							del run_tracker[x.name]
							status['complete'].add(x.name)
							# Delete gene pickle
							if config['cluster']['purge']: 
								(temp_dir/f"{x.name}.gene").unlink(missing_ok=True)
							logger.info(f"closed\t{x.name}")
						elif len(temp) < config['cluster']['max_runs']: # Submit next attempt
							new_run_num = np.arange(len(temp),min(config['cluster']['max_runs'],len(temp)+config['cluster']['num_runs']))
							for i in new_run_num: run_queue.appendleft(Task('run',x.name,i))
							run_tracker[x.name] = np.concatenate((temp,np.zeros(len(new_run_num))))
						else:
							del run_tracker[x.name]
							status['diverged'].add(x.name)
							if config['cluster']['purge']:
								(temp_dir/f"{x.name}.gene").unlink(missing_ok=True)
							logger.info(f"Diverged\t{x.name}")

				except JobStatusError as err:
					if x.attempt < 3:
						logger.info(f"rerun\t{x.name}\t{x.run}\t{err.args[0]}")
						run_queue.appendleft(x)
					else:
						logger.info(f"error\t{x.name}\t{x.run}\t{err.args[0]}")
						if x.name in run_tracker.keys():
							status['error'].add(x.name)

		# Submit remaining tasks
		tasks,load_queue,compile_queue,run_queue = submit_queue(cmd,tasks,load_queue,compile_queue,run_queue,config_path,log_dir,config['cluster'])
	return status

def task_watcher(cmd:str,config_path:Path) -> None:
	# Initialize logger
	logger = logging.getLogger('__main__')

	with open(config_path,'r') as file:
		config:dict = yaml.safe_load(file)

	# Initialize paths
	main_dir = Path(config['output']['directory'])
	main_dir.mkdir(parents=True,exist_ok=True)
	log_dir = main_dir/'slurm'
	log_dir.mkdir(parents=True,exist_ok=True)
	temp_dir = main_dir/'temp'
	temp_dir.mkdir(parents=True,exist_ok=True)
	out_dir = main_dir/'out'
	out_dir.mkdir(parents=True,exist_ok=True)
	function_dir = Path(config['files']['function_directory'])
	function_dir.mkdir(parents=True,exist_ok=True)

	# Load gene annotations
	df = pd.read_csv(config['files']['annotation'],sep='\t')
	genome = unpack_genome(df)
	
	# Save genome to file
	with open(temp_dir/'genome.db','wb') as fb: pickle.dump(genome,fb)
	logger.info('Parsed Genome')

	# List genes in order of length
	gene_list = [x for x in genome.keys()]
	gene_length = [max(genome[k].txend) - min(genome[k].txstart) for k in gene_list]
	gene_list = [gene_list[i] for i in np.flip(np.argsort(gene_length))]
	
	# Initialize gene queues
	status = {'complete':set(), 'error':set(), 'diverged':set(), 'failed':set(), 'event':set()}
	init_events = ['C0','F0T0C0J0_0','F0F1T0C0J0_0J1_0','F0T0T1C0J0_0J0_1','F0T0F1T1C0J0_0J0_1J1_1']

	# Initialize submission queues
	load_queue = deque([Task('load',g) for g in gene_list])
	compile_queue = deque([Task('compile',e) for e in init_events])
	run_queue = deque()

	# Initialize event trackers
	gene2event = {}
	event2gene = {e:[] for e in init_events}
	gene2optional = {}
	optional2gene = {}
	compiled_events = set()
	failed_events = set()
	run_tracker = {}

	status = task_loop(cmd,config,log_dir,function_dir,temp_dir,config_path,gene_list,load_queue,compile_queue,run_queue,status,compiled_events,failed_events,event2gene,gene2event,optional2gene,gene2optional,run_tracker)

	logger.info(status_check(gene_list,status))
	logger.info('done')

def unpack_log(log_dir:Path) -> dict[str,dict]:
	logs = {'load':{},'compile':{},'run':defaultdict(dict)}
	for filename in log_dir.iterdir():	
		try:
			with open(filename,'r') as file:
				for line in file: pass
			temp = filename.stem.split('.')
			x = temp[0]
			if x == 'run':
				g = temp[1].split('_')[0]
				r = temp[1].split('_')[1]
				logs[x][g][int(r)] = line
			else:
				g = temp[1]
				logs[x][g] = line
		except (FileNotFoundError, FileExistsError, PermissionError, IsADirectoryError, EOFError): continue # Unable to open file
		except (IndexError, ValueError): continue # Unable to parse the output
	logs['run'] = dict(logs['run'])
	return logs

def task_cleanup(cmd:str,config_path:Path) -> None:
	logger = logging.getLogger('__main__')

	with open(config_path,'r') as file:
		config = yaml.safe_load(file)

	# Initialize paths
	main_dir = Path(config['output']['directory'])
	log_dir = main_dir/'slurm'
	temp_dir = main_dir/'temp'
	out_dir = main_dir/'out'
	function_dir = Path(config['files']['function_directory'])

	# Load gene annotations
	with open(temp_dir/'genome.db','rb') as fb: genome:dict[str,GeneSimple] = pickle.load(fb)
	logger.info('Loaded Genome')

	# Allocate gene list
	status = {'complete':set(), 'error':set(), 'diverged':set(), 'failed':set(), 'event':set()}

	# Initialize submission queues
	load_queue = deque()
	compile_queue = deque()
	run_queue = deque()

	# Initialize event trackers
	gene2event = {}
	event2gene = {}
	gene2optional = {}
	optional2gene = {}
	compiled_events = set()
	failed_events = set()

	logs = unpack_log(log_dir)
	logger.info('Unpacked logs')

	# Loop through events
	for event,line in logs['compile'].items():
		if line == 'True\n': compiled_events.add(event)
		else: # Event didn't compile
			if (function_dir/f"{event}.py").exists():
				# File exists, so it may have compiled after watcher closed.
				compile_queue.append(Task('compile',event))
				event2gene[event] = []
			else:
				# File no longer exists, indicating it was closed while watcher was running.
				failed_events.add(event)

	# List genes in order of length
	gene_list = [x for x in genome.keys()]
	gene_length = [max(genome[k].txend) - min(genome[k].txstart) for k in gene_list]
	gene_list = [gene_list[i] for i in np.flip(np.argsort(gene_length))]

	# Check gene status
	run_tracker = {}
	for gene in gene_list:
		if gene in logs['run'].keys():
			# Get run records
			temp = np.zeros(len(logs['run'][gene])) # RSS of completed runs
			x = [] # List of runs that exited without an RSS
			for r,line in logs['run'][gene].items():
				try: temp[r] = float(line[:-1].split('\t')[1])
				except (IndexError, ValueError): x.append(r)
			
			# Submit pending tasks.
			if len(x) != 0: # Still have pending runs
				for i in x: run_queue.append(Task('run',gene,i))
				run_tracker[gene] = temp
			elif np.sum(temp - min(temp) < 0.001*min(temp)) > 2: #Runs are converged
				status['complete'].add(gene)
			elif len(temp) < config['cluster']['max_runs']:
				new_run_num = np.arange(len(temp),min(config['cluster']['max_runs'],len(temp)+config['cluster']['num_runs']))
				for i in new_run_num: run_queue.appendleft(Task('run',gene,i))
				run_tracker[gene] = np.concatenate((temp,np.zeros(len(new_run_num))))
			else: status['diverged'].add(gene)

		elif gene in logs['load'].keys():
			line:str = logs['load'][gene]
			temp = line[:-1].split('\t')

			if temp[:-1] in set(['cov','tss','tes','distance']): # Gene failed to pass loading criteria
				status['failed'].add(gene)
				continue
			elif Path(temp_dir/f'{gene}.gene').exists(): # Gene output exists
				# Check status of events
				temp = temp[1].split(',')
				if config['files']['write_events']:
					if any([e in failed_events for e in temp]) or any([len(e) > 225 for e in temp]):
						status['event'].add(gene)
						continue
				else:
					if any([e not in compiled_events for e in temp]):
						status['event'].add(gene)
						continue
				temp_events = []
				for e in temp:
					if e in compiled_events: continue
					elif e in event2gene.keys():
						event2gene[e].append(gene)
					else:
						event2gene[e] = [gene]
						compile_queue.append(Task('compile',e))
					temp_events.append(e)
				if len(temp_events) > 0:
					gene2event[gene] = temp_events
				else:
					run_tracker[gene] = np.zeros(config['cluster']['num_runs'])
					for i in range(config['cluster']['num_runs']):
						run_queue.append(Task('run',gene,i))
			else: # Gene crashed.
				load_queue.append(Task('load',gene))
		else: # Gene was never submitted
			load_queue.append(Task('load',gene))

	# Task loop
	logger.info('Updated queues')
	status = task_loop(cmd,config,log_dir,function_dir,temp_dir,config_path,gene_list,load_queue,compile_queue,run_queue,status,compiled_events,failed_events,event2gene,gene2event,optional2gene,gene2optional,run_tracker)

	logger.info(status_check(gene_list,status))
	logger.info('done')

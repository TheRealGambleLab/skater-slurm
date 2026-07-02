import subprocess
import numpy as np

from uuid import uuid4
from pathlib import Path
from collections import deque

from .slurm import submit_sbatch, get_usage, currently_running, clear_held_jobs

class JobStatusError(Exception): pass

class Task:
	def __init__(self,proc:str,name:str,run:int=0):
		self.type = proc # 'load', 'compile', or 'run'
		self.name = name # Gene or Event name
		self.run = run # replicate number
		self.id = str(uuid4())[:8]
		self.attempt = 0 # First attempt

class TaskStream:
	def __init__(self,load_queue:deque[Task],compile_queue:deque[Task],run_queue:deque[Task],cmd:str,config_path:Path,log_dir:Path,cluster_config:dict):
		self.tasks:list[Task] = []
		self.load_queue= load_queue
		self.compile_queue = compile_queue
		self.run_queue = run_queue
		self.cmd = cmd
		self.config_path = config_path
		self.log_dir = log_dir
		self.cluster_config = cluster_config

	def submit_queue(self) -> None:
		# Determine remaining partition usage
		x_0,x_1,x_2 = get_usage(self.cluster_config)

		for _ in range(min(x_0,len(self.load_queue))):
			x = self.load_queue.popleft()
			submit_sbatch(self.cluster_config['partition'][0],f"{x.name}_{x.id}",self.cluster_config['mem'][0],self.cluster_config['time_limit'][0],self.cluster_config['cpu'][0],(self.log_dir/(f'load.{x.name}.out')).resolve(),f"{self.cmd} load --gene {x.name} --config {self.config_path.resolve()}\n")
			x.attempt += 1
			self.tasks.append(x)
		
		for _ in range(min(x_1,len(self.compile_queue))):
			x = self.compile_queue.popleft()
			submit_sbatch(self.cluster_config['partition'][1],f"{x.name}_{x.id}",self.cluster_config['mem'][1],self.cluster_config['time_limit'][1],self.cluster_config['cpu'][1],(self.log_dir/(f'compile.{x.name}.out')).resolve(),f"{self.cmd} compile --event {x.name} --config {self.config_path.resolve()}\n")
			x.attempt += 1
			self.tasks.append(x)
		
		for _ in range(min(x_2,len(self.run_queue))):
			x = self.run_queue.popleft()
			submit_sbatch(self.cluster_config['partition'][2],f"{x.name}_{x.id}",self.cluster_config['mem'][2],self.cluster_config['time_limit'][2],self.cluster_config['cpu'][2],(self.log_dir/(f'run.{x.name}_{x.run}.out')).resolve(),f"{self.cmd} run --gene {x.name} --run {x.run} --config {self.config_path.resolve()}\n")
			x.attempt += 1
			self.tasks.append(x)

	def task_status(self) -> list[Task]:
		# Returns completed tasks
		completed:list[Task] = []
		pending:list[Task] = []
		
		# Get list of currently running jobs
		stdout = currently_running(self.cluster_config['user'])
		if len(stdout) == 0: return completed

		# Check each tasks
		for x in self.tasks:
			if f"{x.name}_{x.id}" not in stdout: 
				completed.append(x)
			else:
				pending.append(x)

		# Save currently running tasks
		self.tasks = pending
		return completed

	def check_pending(self) -> int:
		return len(self.tasks) + len(self.load_queue) + len(self.compile_queue) + len(self.run_queue)

	def release_held(self) -> None:
		return clear_held_jobs(self.cluster_config['user'])

	def compile(self,task,immediately:bool=False) -> None:
		# Submit new tasks to compilation queue
		if immediately: self.compile_queue.appendleft(task)
		else: self.compile_queue.append(task)

	def run(self,task,immediately:bool=False) -> None:
		# Submit new tasks to optimization queue
		if immediately: self.run_queue.appendleft(task)
		else: self.run_queue.append(task)

class EventStatus:
	def __init__(self,event_code:str,log_dir:Path,function_dir:Path,local:bool=True):
		self.code = event_code
		self.log_path = log_dir / f'compile.{self.code}.out'
		self.function_path = function_dir / f'{self.code}.py'
		self.task = Task('compile',self.code)
		self.local = local

		self.compiled = False
		self.failed = False

		self.dependent_genes:list['GeneStatus'] = []
	
	def addGene(self,gene:'GeneStatus') -> None:
		# Adds gene to dependent events
		self.dependent_genes.append(gene)

	def close(self) -> list['GeneStatus']:
		# Returns dependent events
		out = self.dependent_genes
		del self.dependent_genes
		return out

	def check_resubmission(self) -> bool:
		# Check if job fails to match resubmission criteria
		if self.task.attempt >= 3 or 'OOM Killed' in self.message or 'maximum recursion' in self.message:
			# Update status
			self.failed = True
			return True
		else: return False

	def check_compile(self) -> bool:
		# Checks if event was compiled
		if self.failed:
			return True

		# Check if log file was created
		try:
			if not self.log_path.exists():
				self.message = 'Job Failed'
				return self.check_resubmission()
		except OSError:
			# File name too long
			self.message = 'File too long'
			self.failed = True
			return True
		
		# Read log file
		with open(self.log_path) as file:
			line = ''
			for line in file: pass
		self.message = line[:-1]
		if self.message == 'False':
			self.failed = True
			return True
		elif self.message == 'True': 
			self.compiled = True
			return True
		else:
			return self.check_resubmission()

	def purge(self) -> None:
		try: self.function_path.unlink(missing_ok=True)
		except OSError: pass

class GeneStatus:
	def __init__(self, gene_name:str, log_dir:Path, function_dir:Path, temp_dir:Path, out_dir:Path, event_dictionary: dict[str,EventStatus], num_runs:int, max_runs:int, optionals:bool):
		self.name = gene_name

		# Global parameters
		self.log_dir = log_dir
		self.function_dir = function_dir
		self.temp_dir = temp_dir
		self.out_dir = out_dir
		self.event_dictionary = event_dictionary
		self.optional_events_allowed = optionals

		# Optimization parameters
		self.runs:list[Task] = [] # All outstanding runs for gene
		self.scores:list[float] = [] # Scores for each run
		self.max_runs:int = max_runs
		self.batch_size:int = num_runs
		self.threshold:float = 0.001

		# Gene status parameters
		self.failed = False # Gene failed to load
		self.canceled = False # Events failed so runs were canceled
		self.running = False # Required events have been completed
		self.closed = False # Gene sucessfully optimized
		self.diverged = False # Gene failed to optimize reproducibly

	def converganceCheck(self) -> bool:		
		# Check if any runs are above convergance threshold
		best = min(self.scores)
		if np.sum([(s - best) < self.threshold*best for s in self.scores]) > 2: # Best score has been replicated twice
			return True
		else: return False

	def submitRuns(self) -> list[Task]:
		# Generate new tasks
		n_runs = len(self.runs)
		out = [Task('run',self.name,i) for i in range(n_runs,min(n_runs+self.batch_size,self.max_runs))]

		# Add task to record of runs
		for x in out:
			self.runs.append(x)
			self.scores.append(np.nan)

		return out

	def initialSubmit(self) -> list[Task]:
		if self.canceled: return []

		# Check if any required events have failed
		if any([event.failed for event in self.required]):
			self.canceled = True
			return []

		# Check if all events are done
		if all([event.compiled for event in self.required]) and all([event.compiled or event.failed for event in self.optional]):
			self.running = True
			return self.submitRuns()
		else: return []

	def check_load(self) -> list[Task]:
		# Check if log file was created
		log_path = self.log_dir / f"load.{self.name}.out"
		if not log_path.exists(): 
			self.failed = True
			raise JobStatusError('Job Failed')

		# Parse log file
		with open(log_path) as file:
			for line in file: pass
		temp = line[:-1].split('\t')

		if temp[0] != 'True': 
			# Did not return as properly completed
			self.failed = True
			raise JobStatusError(line[:-1])
		else:
			if ';' in temp[1]:
				temp1 = temp[1].split(';')
				required = [i for i in temp1[0].split(',') if len(i)>0]
				optional = [i for i in temp1[1].split(',') if len(i)>0]
			else:
				required = [i for i in temp[1].split(',') if len(i)>0]
				optional = []

		# Check if output file was created
		gene_path = self.temp_dir / f"{self.name}.gene"
		if not gene_path.exists(): 
			self.failed = True
			raise JobStatusError('Missing Output')
		else: self.failed = False

		# Get events
		new_events:list[EventStatus] = []
		self.required:list[EventStatus] = []
		self.optional:list[EventStatus] = []
		for x in required:
			if x not in self.event_dictionary.keys():
				# Create new event
				event = EventStatus(x,self.log_dir,self.function_dir)
				event.addGene(self)
				new_events.append(event)
			else:
				event = self.event_dictionary[x]
				if (not event.compiled) and (not event.failed):
					event.addGene(self)
			self.required.append(event)
		if self.optional_events_allowed:
			for x in optional:
				if x not in self.event_dictionary.keys():
					# Create new event
					event = EventStatus(x,self.log_dir,self.function_dir)
					event.addGene(self)
					new_events.append(event)
				else:
					event = self.event_dictionary[x]
					if (not event.compiled) and (not event.failed):
						event.addGene(self)
				self.optional.append(event)
		
		# Check if any required events are closed and failed:
		out = []
		if any([x.failed for x in self.required]):
			# Block gene from submitting any jobs in the future.
			self.canceled = True
		else:
			for x in new_events:
				self.event_dictionary[x.code] = x
				out.append(x.task)
		return out

	def check_run(self,run_number:int) -> list[Task]:
		path = self.log_dir / f"run.{self.name}_{run_number}.out"
		if not path.exists(): raise JobStatusError('Job Failed')

		# Get RSS
		with open(path) as file:
			for line in file: pass
		try:
			temp = line[:-1].split('\t')
			rss = float(temp[1])
		except (IndexError, ValueError): raise JobStatusError(line[:-1])
		self.scores[run_number] = rss

		# Check if any runs are still outstanding
		if any(np.isnan(self.scores)): return []

		# Check if gene is converged or if new runs are needed:
		if self.converganceCheck():
			self.closed = True
			return []
		else:
			out = self.submitRuns()
			# Need to submit more runs, but none are available.
			if len(out) == 0: self.diverged = True
			return out

	def purge(self) -> None:
		(self.temp_dir/f"{self.name}.gene").unlink(missing_ok=True)
	
	def update_status(self) -> list[Task]:
		scores = []
		missing_runs = []
		for i in range(self.max_runs):
			path = self.log_dir / f"run.{self.name}_{i}.out"
			if path.exists():
				with open(path) as file:
					for line in file: pass
					try:
						temp = line[:-1].split('\t')
						rss = float(temp[1])
					except (IndexError, ValueError):
						rss = np.nan
						missing_runs.append(Task('run',self.name,i))
					scores.append(rss)		
			else:
				scores.append(np.nan)
				missing_runs.append(Task('run',self.name,i))
		self.scores = scores

		# Check if gene is converged
		if self.converganceCheck():
			self.closed = True
			return []
		elif len(missing_runs) == 0:
			self.diverged = True
			return []
		else:
			return missing_runs

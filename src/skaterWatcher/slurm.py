
import subprocess

from time import sleep
from pathlib import Path

def submit_sbatch(partition:str,name:str,mem:str,time:str,cpu:int,out_path:Path,cmd:str) -> subprocess.CompletedProcess:
	batch_command = f"#!/bin/bash\n#SBATCH -p {partition}\n#SBATCH --job-name={name}\n#SBATCH --mem={mem}\n#SBATCH --time={time}\n#SBATCH --cpus-per-task={cpu}\n#SBATCH --open-mode=append\n#SBATCH --output={out_path.resolve()}\n{cmd}"
	proc = subprocess.run(['echo', '-e',batch_command], check=True,text=True,capture_output=True)
	output = subprocess.run(['sbatch'],input=proc.stdout,capture_output=True,text=True)
	return output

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

def currently_running(user:str) -> str:
		try: 
			output = subprocess.run(['squeue','-u',user,'--format=%j'], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
		except (subprocess.CalledProcessError, TimeoutError):  
			return ''
		return output.stdout

def clear_held_jobs(user:str) -> None:
	try:
		output = subprocess.run(['squeue','--user',user,'--state=PD',f"--format=%i %T %R"],stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
		for line in output.stdout.splitlines()[1:]:
			job_id, state, reason = line.split(maxsplit=2)
			if 'launch failed' in reason:
				x = subprocess.run(['scontrol','release',job_id], text=True)
	except (subprocess.CalledProcessError, TimeoutError):  
		pass
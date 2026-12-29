"""Local opt-in service fixtures. No existing databases or brokers are used."""
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

from src.streaming.__main__ import create_topics


@pytest.fixture(scope="module")
def dsn():
    if not os.getenv("AEGIS_TEST_PG_BIN"):
        pytest.skip("Set AEGIS_TEST_PG_BIN to run an isolated PostgreSQL cluster")
    binaries = Path(os.environ["AEGIS_TEST_PG_BIN"]).resolve()
    with tempfile.TemporaryDirectory(dir="/tmp") as directory:
        data = Path(directory) / "cluster"
        subprocess.run([binaries / "initdb", "-D", data, "-U", "aegis_test",
                        "--locale=C", "--encoding=UTF8", "--auth-local=trust",
                        "--auth-host=reject"], check=True)
        ctl = [binaries / "pg_ctl", "-D", data, "-w"]
        subprocess.run([*ctl, "-l", str(data / "log"), "-o",
                        f"-h '' -k {directory} -c shared_buffers=16MB", "start"], check=True)
        try:
            yield f"postgresql://aegis_test@/postgres?host={directory}"
        finally:
            subprocess.run([*ctl, "-m", "fast", "stop"], check=True)


@pytest.fixture(scope="module")
def broker(tmp_path_factory):
    if not os.environ.get("AEGIS_TEST_KAFKA_HOME"):
        pytest.skip("Set AEGIS_TEST_KAFKA_HOME for the loopback Kafka integration")
    home = Path(os.environ["AEGIS_TEST_KAFKA_HOME"]).resolve()
    root = tmp_path_factory.mktemp("kraft")
    java = [os.environ.get("AEGIS_TEST_JAVA", "java"), "-Xms96m", "-Xmx256m",
            "-XX:ActiveProcessorCount=2", "-cp", str(home / "libs/*")]
    with socket.socket() as one, socket.socket() as two:
        one.bind(("127.0.0.1", 0))
        two.bind(("127.0.0.1", 0))
        address = "127.0.0.1:" + str(one.getsockname()[1])
        controller = "127.0.0.1:" + str(two.getsockname()[1])
    config = root / "broker.properties"
    config.write_text(f"""process.roles=broker,controller
node.id=1
controller.quorum.bootstrap.servers={controller}
listeners=PLAINTEXT://{address},CONTROLLER://{controller}
advertised.listeners=PLAINTEXT://{address}
controller.listener.names=CONTROLLER
inter.broker.listener.name=PLAINTEXT
listener.security.protocol.map=CONTROLLER:PLAINTEXT,PLAINTEXT:PLAINTEXT
log.dirs={root}/logs
offsets.topic.replication.factor=1
offsets.topic.num.partitions=1
group.initial.rebalance.delay.ms=0
auto.create.topics.enable=false
""")
    tool = [*java, "kafka.tools.StorageTool"]
    cluster = subprocess.check_output([*tool, "random-uuid"], text=True).strip()
    subprocess.run([*tool, "format", "--standalone", "-t", cluster, "-c", config], check=True)
    logfile = root / "server.log"
    with logfile.open("w") as output:
        process = subprocess.Popen([*java, "kafka.Kafka", config], stdout=output,
                                   stderr=subprocess.STDOUT, cwd=root)
        try:
            for _ in range(200):
                if process.poll() is not None:
                    pytest.fail(logfile.read_text()[-1800:])
                try:
                    with socket.create_connection(("127.0.0.1", int(address.split(":")[1])), .2):
                        break
                except OSError:
                    time.sleep(.1)
            create_topics(address)
            yield address
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()

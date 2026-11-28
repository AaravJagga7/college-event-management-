# Jenkins LTS controller, configured entirely as code (no setup wizard).
FROM jenkins/jenkins:2.568.3-lts-jdk21
ENV JAVA_OPTS="-Djenkins.install.runSetupWizard=false" \
    CASC_JENKINS_CONFIG=/usr/share/jenkins/casc
COPY plugins.txt /usr/share/jenkins/ref/plugins.txt
RUN jenkins-plugin-cli --plugin-file /usr/share/jenkins/ref/plugins.txt
COPY casc.yaml seed.groovy /usr/share/jenkins/casc/

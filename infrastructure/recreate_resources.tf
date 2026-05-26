// Terraform to recreate resource group, storage account, container, and assign Storage Blob Data Reader role(s).
// WARNING: This will create resources; destroying existing resources is destructive — run with care.

terraform {
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.0"
    }
  }
  required_version = ">= 1.0.0"
}

provider "azurerm" {
  features {
    resource_group {
      prevent_deletion_if_contains_resources = false
    }
  }
}

variable "subscription_id" {
  type        = string
  description = "Subscription ID where resources will be created"
}

variable "location" {
  type    = string
  default = "westus2"
}

variable "resource_group_name" {
  type    = string
  default = "regatasp"
}

variable "storage_account_name" {
  type        = string
  description = "Unique storage account name"
  default     = "fraudml6848148652"
}

variable "container_name" {
  type    = string
  default = "azureml-blobstore-39c1138c-866d-4450-b78b-44a90a8279ff"
}

# Optional: principal IDs (workspace and compute) to grant Storage Blob Data Reader
variable "principal_ids" {
  type        = list(string)
  description = "List of principal IDs to grant Storage Blob Data Reader (workspace/compute identities). Leave empty if not used."
  default     = []
}

# Well-known role definition id for Storage Blob Data Reader
locals {
  storage_blob_data_reader_role_id = "/subscriptions/${var.subscription_id}/providers/Microsoft.Authorization/roleDefinitions/2a2b9908-6ea1-4ae2-8e65-a410df84e7d1"
}

resource "azurerm_resource_group" "rg" {
  name     = var.resource_group_name
  location = var.location
}

resource "azurerm_storage_account" "sa" {
  name                     = var.storage_account_name
  resource_group_name      = azurerm_resource_group.rg.name
  location                 = azurerm_resource_group.rg.location
  account_tier             = "Standard"
  account_replication_type = "LRS"
  tags = {
    project = "fraud-detection"
  }
}

resource "azurerm_storage_container" "container" {
  name                  = var.container_name
  storage_account_name  = azurerm_storage_account.sa.name
  container_access_type = "private"
}

# Assign Storage Blob Data Reader to each provided principal ID
resource "azurerm_role_assignment" "blob_reader" {
  for_each = { for id in var.principal_ids : id => id }
  scope                            = azurerm_storage_account.sa.id
  role_definition_id               = local.storage_blob_data_reader_role_id
  principal_id                     = each.value
  skip_service_principal_aad_check = true
}

output "storage_account_name" {
  value = azurerm_storage_account.sa.name
}

output "storage_container" {
  value = azurerm_storage_container.container.name
}

output "role_assignments_created" {
  value = keys(azurerm_role_assignment.blob_reader)
}

// Usage notes:
// 1) Fill variable subscription_id (terraform.tfvars or -var). Example terraform.tfvars:
//    subscription_id = "98f0a5e2-9945-4406-93fb-88c05b38b0f1"
//    principal_ids = ["ab0d5631-537f-40d9-a39d-45708aeaeae9", "911635e8-4c68-4aee-ab93-cfaa2047c7ac"]
// 2) Run:
//    terraform init
//    terraform plan -out plan.tfplan
//    terraform apply plan.tfplan
// 3) This module does NOT create the Azure ML workspace or compute because those resources are often created with specialized providers or scripts. After storage and roles are recreated, create the workspace using Azure Portal, CLI, or an ARM template, then add compute and ensure identities match.
// 4) To destroy and recreate everything including workspace/compute, use ARM templates or extend this TF with azurerm_machine_learning_workspace and the appropriate compute resources (requires careful validation).
